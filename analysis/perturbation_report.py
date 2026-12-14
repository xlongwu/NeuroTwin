"""虚拟扰动汇总：跨权重队列对照、矩阵信度、Moran空间先验检验。"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from analysis.interpretability import dump,load_npz,save_npz
from analysis.aal_atlas import load_analysis_atlas,resolve_atlas_path
from analysis.interpretability_report import inference_rows,write_csv
from analysis.next_point_eval import bh_fdr
from analysis.normative_markers import native_covariates
from analysis.official_inference import OFFICIAL_NAME
from analysis.virtual_perturbation import TYPES,DELTAS
from analysis.pathology_dynamics import anchor_cube,icc_absolute
from model import ROOT
from utils.condition_schema import file_sha256

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'


def aal_coordinates(atlas):
    """按图谱标签匹配实际非连续AAL索引，绝不把第i行当作体素标签i。"""
    from nilearn.datasets import fetch_atlas_aal
    standard=fetch_atlas_aal(version='SPM12',verbose=0)
    image=nib.load(standard.maps)
    data=np.asarray(image.dataobj)
    indices=dict(zip(standard.labels,map(int,standard.indices)))
    coordinates=[]
    for name in atlas['micro命名']:
        if name not in indices: raise ValueError(f'AAL标签无法匹配MNI图谱：{name}')
        voxels=np.argwhere(data==indices[name])
        if not len(voxels): raise ValueError(f'AAL标签无对应体素：{name}')
        coordinates.append(nib.affines.apply_affine(image.affine,voxels.mean(0)))
    return np.asarray(coordinates),standard.maps


def spatial_weight(coordinates):
    distance=cdist(coordinates,coordinates)
    off=~np.eye(len(distance),dtype=bool)
    if (distance[off]<=1e-8).any(): raise ValueError('两个AAL分区的质心重合，不能建立倒距离空间权重')
    weight=np.zeros_like(distance)
    weight[off]=1/distance[off]
    return weight


def moran_surrogates(values,coordinates,repeats=10000,seed=2024):
    """singleton谱符号翻转；对固定对称倒距离W精确保留二次型和方差。

    实现对应BrainSpace描述的Moran singleton程序，不依赖新包。
    """
    value=np.asarray(values,float)
    centered=value-value.mean()
    weight=spatial_weight(coordinates)
    h=np.eye(len(value))-np.ones((len(value),len(value)))/len(value)
    eigenvalue,eigenvector=np.linalg.eigh(h@weight@h)
    select=np.abs(eigenvalue)>1e-10
    eigenvector=eigenvector[:,select]
    coefficient=eigenvector.T@centered
    rng=np.random.default_rng(seed)
    sign=rng.choice([-1.,1.],size=(repeats,len(coefficient)))
    surrogates=(sign*coefficient)@eigenvector.T
    return surrogates+value.mean(),weight


def summarize_cell(folder):
    if not (folder/'完整扰动完成.json').exists(): raise ValueError(f'虚拟扰动尚未全量完成：{folder.name}')
    meta=json.loads((folder/'身份.json').read_text())
    first=load_npz(folder/'单元_000_结果.npz')
    labels=[];values=[];reliability=[];rows=[];curves=[]
    metrics=('短程绝对响应','长程PSD变化','长程FC变化','长程区间宽度变化','长程总方差变化','长程SVR变化')
    base={'模型':meta['来源权重']['模型'],'来源权重队列':meta['来源权重']['队列'],'目标队列':meta['目标队列']}
    for path in sorted(folder.glob('单元_*_结果.npz')):
        data=load_npz(path)
        if not np.array_equal(data['subjects'],first['subjects']): raise ValueError('虚拟扰动输入单元的被试未对齐')
        unit=str(data['unit'])
        marker_labels=[tuple(x) for x in data['labels']]
        for condition,(kind,delta) in enumerate(zip(data['types'],data['deltas'])):
            rs=data['response_icc'][condition,:,:8]
            rows.append({**base,'输入单元':unit,'类型':kind,'δ':delta,
                         'R_H1_8_ICC中位数':np.nanmedian(rs),'R_H1_8通过比例':float(np.mean(rs>=.5)),
                         'R_H1_8缺失比例':float(np.mean(~np.isfinite(rs)))})
            for metric in metrics:
                if (metric,'全脑') not in marker_labels:
                    continue
                j=marker_labels.index((metric,'全脑'))
                labels.append((f'{unit}::{kind}::δ{delta}::{metric}','全脑'))
                values.append(data['mean_markers'][:,condition,j])
                reliability.append(data['marker_icc'][condition,j])
                curves.append({**base,'输入单元':unit,'类型':kind,'δ':delta,'指标':metric,
                               '被试等权均值':np.nanmean(data['mean_markers'][:,condition,j]),
                               'ICC':data['marker_icc'][condition,j]})
    return {'subjects':first['subjects'],'labels':labels,'values':np.stack(values,-1),'icc':np.asarray(reliability),
            'identity':meta},rows,curves


def clinical_for(out,model,source,cohort,subjects):
    path=out/'中间产物/特征'/f'{model}_{source}权重_{cohort}_仅共享人口学_test'/'临床协变量.npz'
    c=load_npz(path)
    order=[c['subjects'].tolist().index(s) for s in subjects]
    return {k:v[order] if k in ('subjects','values','valid') else v for k,v in c.items()}


def network_asymmetry(folder,atlas):
    networks=atlas['对应网络'].to_numpy(str)
    names=list(dict.fromkeys(networks))
    cubes=[];subjects=None
    for index,name in enumerate(names):
        result=load_npz(folder/f'单元_{116+index:03d}_结果.npz')
        labels=[tuple(row) for row in result['labels']]
        columns=[labels.index(('短程绝对响应',n)) for n in names]
        chunks=[];ids=[]
        for path in sorted(folder.glob(f'单元_{116+index:03d}_批次_*.npz')):
            with np.load(path) as data:
                chunks.append(data['markers'][:,:,columns]);ids.append(data['subjects'])
        unique,cube=anchor_cube(np.concatenate(ids),np.concatenate(chunks))
        if subjects is not None and not np.array_equal(subjects,unique): raise ValueError('网络扰动被试未对齐')
        subjects=unique;cubes.append(cube)
    response=np.stack(cubes,axis=3)
    count=np.array([(networks==name).sum() for name in names])
    normalized=response/count[None,None,None,:,None]
    asymmetry=normalized-normalized.swapaxes(-1,-2)
    columns=[];labels=[]
    for condition,(kind,delta) in enumerate((t,d) for t in TYPES for d in DELTAS):
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                columns.append(asymmetry[:,:,condition,i,j]);labels.append((f'{names[i]}→{names[j]}::{kind}::δ{delta}','每输入ROI归一化'))
    values=np.stack(columns,-1)
    save_npz(folder/'网络不对称性.npz',subjects=subjects,values=values.mean(1),icc=icc_absolute(values),
             labels=np.asarray(labels,str),raw_response=response.mean((0,1)),normalized_response=normalized.mean((0,1)))
    return {'subjects':subjects,'values':values.mean(1),'icc':icc_absolute(values),'labels':labels}


def spatial_convergence(rows,atlas,coordinates,base):
    frame=pd.DataFrame(rows)
    rois=atlas['micro命名'].tolist()
    networks=atlas['对应网络'].to_numpy(str)
    masks={'DMN':networks=='DMN','前扣带_sgACC代理':np.char.startswith(np.asarray(rois,str),'Cingulum_Ant')}
    output=[]
    # 方向假设预先固定为：队列绝对响应差异在文献先验区域富集（正空间相关）。
    for kind in TYPES:
        for delta in DELTAS:
            betas=[]
            for roi in rois:
                label=f'{roi}::{kind}::δ{delta}::短程绝对响应'
                selected=frame[(frame['标记']==label)&(frame['口径']=='全量test')]
                betas.append(float(selected.iloc[0]['回归系数']) if len(selected) else np.nan)
            beta=np.asarray(betas)
            valid=np.isfinite(beta)
            if valid.sum()<20: continue
            values=np.abs(beta[valid])
            if values.std()<=1e-12: continue
            null,_=moran_surrogates(values,coordinates[valid])
            for name,mask in masks.items():
                target=mask[valid].astype(float)
                if target.std()<=1e-12: continue
                center=target-target.mean()
                observed=np.corrcoef(values,target)[0,1]
                numerator=(null-null.mean(1,keepdims=True))@center
                denominator=np.linalg.norm(null-null.mean(1,keepdims=True),axis=1)*np.linalg.norm(center)
                correlations=numerator/denominator
                p=(1+np.sum(correlations>=observed))/10001
                output.append({**base,'类型':kind,'δ':delta,'先验':name,'可靠ROI数':int(valid.sum()),
                               '绝对组差与先验相关r':observed,'空间置换p':p,
                               '方向':'文献区域绝对组差富集_单侧','空间零分布2.5%':np.percentile(correlations,2.5),
                               '空间零分布97.5%':np.percentile(correlations,97.5),
                               '图谱局限':'前扣带仅为sgACC代理，不能解释为TMS疗效'})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--data_root',type=Path,default=None)
    ns=parser.parse_args();out=ns.out_dir.resolve()
    atlas=load_analysis_atlas(resolve_atlas_path(out,ns.data_root))
    coordinates,image=aal_coordinates(atlas)
    write_csv(out/'表格/AAL脑区空间坐标.csv',[{'ROI':r,'MNI_x':x[0],'MNI_y':x[1],'MNI_z':x[2]}
                                        for r,x in zip(atlas['micro命名'],coordinates)])
    reliability=[];curves=[];group_rows=[];convergence=[];counterfactual=[];asymmetry_rows=[]
    for model in (OFFICIAL_NAME,):
        for source in ('HC','MDD'):
            cells={};asymmetries={}
            for cohort in ('HC','MDD'):
                folder=out/'中间产物/扰动'/f'{model}_{source}权重_{cohort}'
                cell,r,c=summarize_cell(folder)
                cells[cohort]=cell;reliability.extend(r);curves.extend(c)
                asymmetries[cohort]=network_asymmetry(folder,atlas)
                cf=load_npz(folder/'反事实条件响应.npz')
                for j,(metric,region) in enumerate(cf['labels']):
                    counterfactual.append({'模型':model,'来源权重队列':source,'目标队列':cohort,
                       '目标模板队列':str(cf['template']),'指标':metric,'网络':region,
                       '均值':np.nanmean(cf['mean_markers'][:,j]),'ICC':cf['marker_icc'][j],
                       '解释限制':'HC未观测临床字段保持缺失；条件交换含有效性模式变化，不等同健康评分或治疗'})
            hc,mdd=cells['HC'],cells['MDD']
            if hc['labels']!=mdd['labels']: raise ValueError('两队列响应列不一致')
            covariates=[native_covariates(clinical_for(out,model,source,c,cells[c]['subjects'])) for c in ('HC','MDD')]
            demo=np.r_[covariates[0][0],covariates[1][0]]
            valid=np.r_[covariates[0][1],covariates[1][1]]
            sites=np.r_[covariates[0][2],covariates[1][2]]
            group=np.r_[np.zeros(len(hc['subjects'])),np.ones(len(mdd['subjects']))]
            gates=(hc['icc']>=.5)&(mdd['icc']>=.5)
            rows=inference_rows(group,np.r_[hc['values'],mdd['values']],valid,sites,demo,hc['labels'],gates,
                                 f'虚拟扰动_{model}_{source}_全量test')
            rows=[{**r,'模型':model,'来源权重队列':source,'口径':'全量test'} for r in rows]
            group_rows.extend(rows)
            convergence.extend(spatial_convergence(rows,atlas,coordinates,{'模型':model,'来源权重队列':source}))
            ah,am=asymmetries['HC'],asymmetries['MDD']
            ar=inference_rows(group,np.r_[ah['values'],am['values']],valid,sites,demo,ah['labels'],
                               (ah['icc']>=.5)&(am['icc']>=.5),f'虚拟扰动_{model}_{source}_网络不对称性')
            asymmetry_rows.extend([{**r,'模型':model,'来源权重队列':source} for r in ar])
            print(f'[虚拟扰动/{model}/{source}] 组差与空间先验检验完成',flush=True)
    write_csv(out/'表格/扰动响应矩阵信度.csv',reliability)
    write_csv(out/'表格/扰动幅度响应曲线.csv',curves)
    write_csv(out/'表格/跨权重虚拟扰动组间检验.csv',group_rows)
    write_csv(out/'表格/反事实条件交换汇总.csv',counterfactual)
    write_csv(out/'表格/网络响应不对称性检验.csv',asymmetry_rows)
    frame=pd.DataFrame(convergence,columns=['模型','来源权重队列','类型','δ','先验','可靠ROI数',
        '绝对组差与先验相关r','空间置换p','方向','空间零分布2.5%','空间零分布97.5%','图谱局限'])
    frame['空间BH_q']=bh_fdr(frame['空间置换p'].to_numpy()) if len(frame) else np.nan
    frame.to_csv(out/'表格/扰动与文献环路空间收敛.csv',index=False,encoding='utf-8-sig')
    dump(out/'说明/空间收敛检验协议.json',{'空间坐标图谱':'Nilearn AAL SPM12/AAL.nii','图像SHA256':file_sha256(image),'AAL版本':'SPM12，按标签匹配非连续索引',
          '方法':'Moran singleton谱随机化，10000次，seed2024；对称倒距离W，中心化W的非零特征向量符号翻转',
          '方向':'绝对队列响应差异在DMN/前扣带先验区域富集，单侧；不筛选显著ROI',
          '参考':'https://pmc.ncbi.nlm.nih.gov/articles/PMC7058611/','局限':'质心倒距离近似解剖邻近；非表面旋转检验；前扣带不是sgACC核团'})


if __name__=='__main__': main()
