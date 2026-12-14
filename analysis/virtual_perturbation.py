"""虚拟扰动：固定历史RevIN坐标的全ROI/网络、三型、四档标准化扰动。

每输入单元独立存断点；完整R_ij(H1–32)只作模型内响应，长程统计以PSD/FC/区间为准。
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.interpretability import check_metadata,dump,fixed_revin,load_npz,save_npz
from analysis.aal_atlas import load_analysis_atlas
from analysis.mechanistic_features import mapped_condition,normalized_psd
from analysis.official_downstream import point
from analysis.official_inference import COHORTS,OFFICIAL_NAME,load_official,registered_target_loader
from analysis.pathology_dynamics import anchor_cube,icc_absolute
from main import forecast_batch
from model import ROOT,default_data_root
from utils.condition_schema import ConditionStats,file_sha256,schema_for

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
DELTAS=(-1.,-.5,.5,1.)
TYPES=('平移','缩放','相位置乱','Slow5缩放','Slow4缩放')
PROTOCOL={'版本':2,'方案':OFFICIAL_NAME,'seed':2024,'δ':list(DELTAS),'类型':list(TYPES),
          '输入':'116ROI及图谱7网络，全部test与8锚点，来源权重×两队列',
          '坐标':'原始历史固定均值/标准差的pre-affine RevIN坐标；不重新估计扰动后的RevIN统计量',
          '缩放':'标准化历史乘(1+δ)；δ=-1为整ROI时间方差归零的模型内对照',
          'Slow5缩放':'仅对rFFT 0.010–0.027 Hz频带幅值乘(1+δ)，保留其余频带与DC/Nyquist不变',
          'Slow4缩放':'仅对rFFT 0.027–0.073 Hz频带幅值乘(1+δ)，保留其余频带与DC/Nyquist不变',
          '相位':'rFFT乘exp(iδφ)，φ固定于同锚点同输入单元，DC/Nyquist不变；严格保留各ROI功率谱',
          '概率通道':'基于FP32低秩+对角边缘方差计算90%区间宽度变化、总方差变化与SVR变化',
          '证据':'模型内虚拟响应，不是真实治疗、疾病进展或生物因果',
          '统计主口径':'仅共享人口学；短程全脑绝对响应、长程PSD/FC/概率协方差，8锚点ICC门槛'}


def perturb_history(x,stats,select,kind,delta,phase=None,tr_seconds=2.0):
    if kind not in TYPES: raise ValueError(f'未知扰动：{kind}')
    mean,scale=stats
    standardized=(x-mean)/scale
    result=standardized.clone()
    if kind=='平移': result[:,select]+=delta
    elif kind=='缩放': result[:,select]*=1+delta
    elif kind in ('Slow5缩放','Slow4缩放'):
        freqs=torch.fft.rfftfreq(x.shape[-1],d=float(tr_seconds),device=x.device)
        band=(freqs>=0.010)&(freqs<0.027) if kind=='Slow5缩放' else (freqs>=0.027)&(freqs<=0.073)
        coefficients=torch.fft.rfft(standardized[:,select],dim=-1)
        gain=torch.ones(freqs.shape[0],device=x.device,dtype=coefficients.real.dtype)
        gain[band]=1.0+float(delta)
        result[:,select]=torch.fft.irfft(coefficients*gain,n=x.shape[-1],dim=-1)
    else:
        if phase is None: raise ValueError('相位置乱需要显式固定随机相位')
        coefficients=torch.fft.rfft(standardized[:,select],dim=-1)
        shifted=coefficients*torch.polar(torch.ones_like(phase),delta*phase)
        result[:,select]=torch.fft.irfft(shifted,n=x.shape[-1],dim=-1)
    changed=x.clone()
    changed[:,select]=result[:,select]*scale[:,select]+mean[:,select]
    return changed


def _cov_marginal_and_svr(aux):
    if aux is None:
        return None,None
    if 'marg_var' in aux and 'svr' in aux:
        return np.asarray(aux['marg_var'],dtype=np.float32),np.asarray(aux['svr'],dtype=np.float32)
    if 'L' in aux and 'sigma' in aux:
        l_f=aux['L'].float()
        sig_f=aux['sigma'].float().clamp_min(1e-6)
        lr_var=l_f.square().sum(dim=-1)
        marg_var=lr_var+sig_f.square()
        svr=lr_var/marg_var.clamp_min(1e-12)
        return marg_var.cpu().numpy().astype(np.float32),svr.cpu().numpy().astype(np.float32)
    return None,None


def response_markers(baseline,changed,regions,base_aux=None,changed_aux=None):
    b=point(baseline).float().cpu().numpy();c=point(changed).float().cpu().numpy()
    response=c-b
    short=response[:,:,:8]
    psd=np.abs(normalized_psd(c[:,:,16:])-normalized_psd(b[:,:,16:])).mean(-1)
    def fc(x):
        x=x-x.mean(-1,keepdims=True)
        x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
        return x@x.swapaxes(-1,-2)
    fd=np.abs(fc(c[:,:,16:])-fc(b[:,:,16:])).sum(-1)/(b.shape[1]-1)
    var_b,svr_b=_cov_marginal_and_svr(base_aux)
    var_c,svr_c=_cov_marginal_and_svr(changed_aux)
    if var_b is not None and var_c is not None:
        vb=var_b[:,16:,:].swapaxes(1,2)
        vc=var_c[:,16:,:].swapaxes(1,2)
        sb=svr_b[:,16:,:].swapaxes(1,2)
        sc=svr_c[:,16:,:].swapaxes(1,2)
        width=2.0*1.6448536269514722*(np.sqrt(np.maximum(vc,1e-12))-np.sqrt(np.maximum(vb,1e-12))).mean(-1)
        d_var=(vc-vb).mean(-1)
        d_svr=(sc-sb).mean(-1)
    else:
        width=np.full_like(psd,np.nan)
        d_var=np.full_like(psd,np.nan)
        d_svr=np.full_like(psd,np.nan)
    values=[];labels=[]
    for label,select in regions:
        for metric,value in [('短程有符号响应',short[:,select].mean((1,2))),
                             ('短程绝对响应',np.abs(short[:,select]).mean((1,2))),
                             ('长程PSD变化',psd[:,select].mean(1)),('长程FC变化',fd[:,select].mean(1)),
                             ('长程区间宽度变化',width[:,select].mean(1)),
                             ('长程总方差变化',d_var[:,select].mean(1)),
                             ('长程SVR变化',d_svr[:,select].mean(1))]:
            values.append(value);labels.append((metric,label))
    return response,np.stack(values,-1),labels


class ICCAccumulator:
    """ICC(2,1)充分统计量；避免保存每被试×8×116×32的巨大响应张量。"""
    def __init__(self,features,k=8):
        self.n=0;self.k=k
        self.square=np.zeros(features);self.row_square=np.zeros(features);self.col=np.zeros((k,features))
    def update(self,cube):
        if cube.shape[1]!=self.k: raise ValueError('ICC统计量锚点数不一致')
        if not np.isfinite(cube).all(): raise ValueError('完整响应矩阵出现非有限值')
        z=cube.reshape(len(cube),self.k,-1).astype(float)
        self.n+=len(z);self.square+=(z*z).sum((0,1));self.row_square+=(z.sum(1)**2).sum(0);self.col+=z.sum(0)
    def result(self):
        n,k=self.n,self.k
        if n<3: raise ValueError('ICC响应被试数不足')
        grand=(self.col.sum(0)**2)/(n*k)
        rows=self.row_square/k;columns=(self.col*self.col).sum(0)/n
        msr=(rows-grand)/(n-1);msc=(columns-grand)/(k-1)
        mse=np.maximum(self.square-rows-columns+grand,0)/((n-1)*(k-1))
        denominator=msr+(k-1)*mse+k*(msc-mse)/n
        icc=np.divide(msr-mse,denominator,out=np.full_like(denominator,np.nan),where=denominator>1e-14)
        return self.col.sum(0)/(n*k),icc


def prepare_baseline(model,args,bundle,identity,cohort,ns):
    loader,_,owner,target_args,target_bundle=registered_target_loader(
        identity['模型'],cohort,'test',ns.batch_size,data_root=getattr(ns,'data_root',None))
    folder=ns.out_dir/'中间产物/扰动'/f'{identity["模型"]}_{identity["队列"]}权重_{cohort}'
    folder.mkdir(parents=True,exist_ok=True)
    protocol={**PROTOCOL,'来源权重':identity,'目标队列':cohort,'目标划分哈希':target_bundle['split_hash'],
              '目标条件表SHA256':owner.base_dataset.condition_table.merged_sha256,
              'batch_size':ns.batch_size,'代码SHA256':file_sha256(Path(__file__))}
    check_metadata(folder/'身份.json',protocol)
    stats=ConditionStats.from_dict(schema_for(args.condition_group),bundle['stats'])
    for number,batch in enumerate(loader):
        if getattr(ns,'limit_batches',None) and number>=ns.limit_batches: break
        path=folder/f'基线_{number:04d}.npz'
        if path.exists(): continue
        x,_,mask,_,_=forecast_batch(batch,torch.device(ns.device))
        if not torch.all(mask>0): raise ValueError('扰动分析需要完整K64/H32窗口')
        condition=mapped_condition(batch['subj_id'],owner.base_dataset.condition_table,stats,'仅共享人口学',ns.device)
        with torch.no_grad(): pred,aux=model(x,condition=condition)
        base_var,base_svr=_cov_marginal_and_svr(aux)
        extra={}
        if base_var is not None and base_svr is not None:
            extra={'marg_var':base_var,'svr':base_svr}
        save_npz(path,x=x.cpu().numpy(),pred=pred.cpu().numpy(),subjects=np.asarray(batch['subj_id'],str),
                 cutoff=batch['cutoff'].numpy(),**extra,**{k:v.cpu().numpy() for k,v in condition.items()})
    atlas=load_analysis_atlas(Path(target_args.data_root)/'AAL116.xlsx')
    return folder,atlas


def analyze_unit(model,folder,index,label,select,regions,ns):
    done=folder/f'单元_{index:03d}_完成.json'
    if done.exists(): return
    chunks=defaultdict(list)
    accumulators={(kind,delta):ICCAccumulator(116*32) for kind in TYPES for delta in DELTAS}
    torch_device=torch.device(ns.device)
    baseline_files=sorted(folder.glob('基线_*.npz'))
    if getattr(ns,'limit_batches',None): baseline_files=baseline_files[:ns.limit_batches]
    for number,path in enumerate(baseline_files):
        destination=folder/f'单元_{index:03d}_批次_{number:04d}.npz'
        if destination.exists():
            result=load_npz(destination)
            # 充分统计量也存每批，恢复时无需重新运行网络。
            for j,key in enumerate(accumulators):
                accumulator=accumulators[key]
                accumulator.n+=int(result['n_subjects'])
                accumulator.square+=result['R_square'][j]
                accumulator.row_square+=result['R_row_square'][j]
                accumulator.col+=result['R_columns'][j]
        else:
            batch=load_npz(path)
            x=torch.as_tensor(batch['x'],device=torch_device)
            baseline=torch.as_tensor(batch['pred'],device=torch_device)
            base_aux={'marg_var':batch['marg_var'],'svr':batch['svr']} if 'marg_var' in batch and 'svr' in batch else None
            condition={key:torch.as_tensor(batch[key],device=torch_device) for key in ('cond_z','cond_code','cond_mask')}
            stats_fixed=tuple(v.detach() for v in model.rev_norm._get_statistics(x))
            generator=torch.Generator(device=torch_device).manual_seed(2024+index*100000+number)
            phase=(torch.rand((len(x),int(select.sum()),1,x.shape[-1]//2+1),generator=generator,device=torch_device)*2-1)*np.pi
            phase[...,0]=0;phase[...,-1]=0
            responses=[];marks=[];squares=[];row_squares=[];columns=[]
            with torch.no_grad(),fixed_revin(model,stats_fixed):
                for kind in TYPES:
                    for delta in DELTAS:
                        changed=perturb_history(x,stats_fixed,select,kind,delta,phase if kind=='相位置乱' else None)
                        pred,changed_aux=model(changed,condition=condition)
                        response,marker,labels=response_markers(baseline,pred,regions,base_aux=base_aux,changed_aux=changed_aux)
                        subjects,cube=anchor_cube(batch['subjects'],response)
                        accumulator=ICCAccumulator(116*32)
                        accumulator.update(cube)
                        accumulators[(kind,delta)].update(cube)
                        squares.append(accumulator.square);row_squares.append(accumulator.row_square);columns.append(accumulator.col)
                        marks.append(marker)
            result={'subjects':batch['subjects'],'markers':np.stack(marks,1),
                    'labels':np.asarray(labels,str),'R_square':np.stack(squares),
                    'R_row_square':np.stack(row_squares),'R_columns':np.stack(columns),
                    'n_subjects':np.asarray(len(subjects))}
            save_npz(destination,**result)
        chunks['subjects'].append(result['subjects']);chunks['markers'].append(result['markers'])
    subjects=np.concatenate(chunks['subjects'])
    values=np.concatenate(chunks['markers'])
    unique,cube=anchor_cube(subjects,values)
    # cube: subject×anchor×20扰动条件×区域统计。
    responses=[];reliability=[]
    for accumulator in accumulators.values():
        mean,icc=accumulator.result()
        responses.append(mean.reshape(116,32));reliability.append(icc.reshape(116,32))
    save_npz(folder/f'单元_{index:03d}_结果.npz',subjects=unique,mean_markers=cube.mean(1),
             marker_icc=icc_absolute(cube),labels=result['labels'],response=np.stack(responses),
             response_icc=np.stack(reliability),unit=np.asarray(label),
             types=np.asarray([kind for kind in TYPES for _ in DELTAS],str),
             deltas=np.asarray(DELTAS*len(TYPES)))
    dump(done,{'输入单元':label,'被试数':len(unique),'条件数':len(TYPES)*len(DELTAS),'状态':'全量完成'})
    print(f'[{folder.name}] {index+1}/123输入单元 {label}完成',flush=True)


def run_cell(model,args,bundle,identity,cohort,ns):
    folder,atlas=prepare_baseline(model,args,bundle,identity,cohort,ns)
    networks=atlas['对应网络'].to_numpy(str)
    regions=[('全脑',np.ones(116,bool)),*[(name,networks==name) for name in dict.fromkeys(networks)]]
    units=[(name,np.arange(116)==i) for i,name in enumerate(atlas['micro命名'])]
    units += [('网络_'+name,select) for name,select in regions[1:]]
    for index,(label,select) in enumerate(units):
        analyze_unit(model,folder,index,label,select,regions,ns)
    counterfactual_conditions(model,args,bundle,identity,cohort,folder,regions,ns)
    dump(folder/'完整扰动完成.json',{'输入单元数':len(units),'状态':'全量完成'})


def typical_profile(stats,table,subjects):
    observed,observed_mask=table.align(subjects)
    fields=[spec.name for spec in table.specs]
    values=np.full((1,len(stats.specs)),np.nan,np.float32)
    mask=np.zeros_like(values,np.uint8)
    for j,spec in enumerate(stats.specs):
        if spec.name not in fields: continue
        col=fields.index(spec.name)
        x=observed[observed_mask[:,col].astype(bool),col]
        if len(x):
            if spec.is_continuous: value=np.median(x)
            else:
                codes,counts=np.unique(x,return_counts=True)
                value=codes[np.argmax(counts)]
            values[0,j]=value;mask[0,j]=1
    z,code=stats.encode(values,mask)
    return {'cond_z':z,'cond_code':code,'cond_mask':mask.astype(np.float32)}


def counterfactual_conditions(model,args,bundle,identity,cohort,folder,regions,ns):
    destination=folder/'反事实条件响应.npz'
    if destination.exists(): return
    other='HC' if cohort=='MDD' else 'MDD'
    _,_,reference,_,_=registered_target_loader(
        identity['模型'],other,'train',ns.batch_size,data_root=getattr(ns,'data_root',None))
    _,_,owner,_,_=registered_target_loader(
        identity['模型'],cohort,'test',ns.batch_size,data_root=getattr(ns,'data_root',None))
    stats=ConditionStats.from_dict(schema_for(args.condition_group),bundle['stats'])
    profile=typical_profile(stats,reference.base_dataset.condition_table,reference.get_train_subjects())
    save_npz(folder/'反事实训练模板.npz',**profile)
    chunks=defaultdict(list)
    accumulator=ICCAccumulator(116*32)
    baseline_files=sorted(folder.glob('基线_*.npz'))
    if getattr(ns,'limit_batches',None): baseline_files=baseline_files[:ns.limit_batches]
    for path in baseline_files:
        batch=load_npz(path)
        x=torch.as_tensor(batch['x'],device=ns.device)
        original=mapped_condition(batch['subjects'],owner.base_dataset.condition_table,stats,'完整条件_描述性',ns.device)
        swapped={key:torch.as_tensor(value,device=ns.device).expand(len(x),-1) for key,value in profile.items()}
        with torch.no_grad():
            baseline,b_aux=model(x,condition=original)
            changed,c_aux=model(x,condition=swapped)
        response,marker,labels=response_markers(baseline,changed,regions,base_aux=b_aux,changed_aux=c_aux)
        _,cube=anchor_cube(batch['subjects'],response)
        accumulator.update(cube)
        chunks['subjects'].append(batch['subjects']);chunks['markers'].append(marker)
    subjects,cube=anchor_cube(np.concatenate(chunks['subjects']),np.concatenate(chunks['markers']))
    response,icc=accumulator.result()
    save_npz(destination,subjects=subjects,mean_markers=cube.mean(1),marker_icc=icc_absolute(cube),
             labels=np.asarray(labels,str),response=response.reshape(116,32),response_icc=icc.reshape(116,32),
             template=np.asarray(other))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',required=True)
    parser.add_argument('--batch_size',type=int,default=32)
    parser.add_argument('--models',nargs='+',choices=[OFFICIAL_NAME],default=[OFFICIAL_NAME])
    parser.add_argument('--data_root',type=Path,default=default_data_root())
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--limit_batches',type=int,default=None)
    ns=parser.parse_args()
    if ns.batch_size%8 or ns.batch_size<8: raise ValueError('扰动batch_size须为8的正整数倍')
    ns.out_dir=ns.out_dir.resolve()
    dump(ns.out_dir/'说明/标准化虚拟扰动协议.json',PROTOCOL)
    for name in ns.models:
        for source in COHORTS:
            model,args,bundle,identity=load_official(name,source,ns.device,ns.batch_size,data_root=ns.data_root)
            for cohort in COHORTS: run_cell(model,args,bundle,identity,cohort,ns)
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__=='__main__': main()
