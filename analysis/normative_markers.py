"""常模标记：HC-train年龄/性别/站点参照、独立test偏离及电路分数。

正式概率方案的HC/MDD两份权重各自用同一权重的HC-train拟合，不混合own-weight特征。
所有拟合参数仅来自HC-train；HC-val/test校准及8锚点ICC是验证门槛。
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis.interpretability import dump, load_npz, save_npz
from analysis.aal_atlas import load_analysis_atlas
from analysis.interpretability_report import features, inference_rows, write_csv
from analysis.next_point_eval import bh_fdr
from analysis.official_inference import OFFICIAL_NAME
from analysis.pathology_dynamics import anchor_cube, icc_absolute
from model import ROOT, default_data_root
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'


def native_covariates(clinical):
    fields=clinical['fields'].tolist()
    columns=[fields.index(n) for n in ('Age','Sex')]
    values=clinical['values'][:,columns].astype(float)
    valid=clinical['valid'][:,columns].all(1)&np.isfinite(values).all(1)
    sites=np.asarray([parse_site(s) for s in clinical['subjects']])
    return values,valid,sites


@dataclass
class DemographicReference:
    age_mean: float
    age_scale: float
    sexes: np.ndarray
    sites: np.ndarray

    @classmethod
    def fit(cls, values, valid, sites):
        age=values[valid,0]
        if len(age)<10 or age.std()<=1e-12:
            raise ValueError('HC-train人口学参照不足或年龄常量')
        return cls(float(age.mean()),float(age.std()),np.unique(values[valid,1]),np.unique(sites[valid]))

    def transform(self, values, valid, sites):
        known=valid & np.isin(sites,self.sites)&np.isin(values[:,1],self.sexes)
        matrix=np.column_stack([np.ones(len(values)),(values[:,0]-self.age_mean)/self.age_scale,
                                *[(values[:,1]==v).astype(float) for v in self.sexes[1:]],
                                *[(sites==v).astype(float) for v in self.sites[1:]]])
        matrix[~known]=np.nan
        return matrix,known


def fit_gaussian_reference(design, targets):
    """多输出OLS均值与残差自由度校正σ；缺失特征按完整训练病例拟合。"""
    d=design.shape[1]
    coefficient=np.full((d,targets.shape[1]),np.nan)
    scale=np.full(targets.shape[1],np.nan)
    counts=np.zeros(targets.shape[1],int)
    design_valid=np.isfinite(design).all(1)
    grouped={}
    for j in range(targets.shape[1]):
        valid=design_valid&np.isfinite(targets[:,j])
        grouped.setdefault(valid.tobytes(),(valid,[]))[1].append(j)
    for valid,columns in grouped.values():
        x,y=design[valid],targets[valid][:,columns]
        rank=np.linalg.matrix_rank(x)
        if len(x)-rank<5:
            continue
        beta=np.linalg.lstsq(x,y,rcond=None)[0]
        residual=y-x@beta
        sigma=np.sqrt(np.square(residual).sum(0)/(len(x)-rank))
        coefficient[:,columns]=beta
        scale[columns]=np.where(sigma>1e-10,sigma,np.nan)
        counts[columns]=len(x)
    return coefficient,scale,counts


def normative_z(values,design,coefficient,scale):
    if values.ndim==3:
        return (values-(design@coefficient)[:,None,:])/scale
    return (values-design@coefficient)/scale


def calibration_pvalues(values):
    """HC独立参照负控：z均值0与方差1；双侧，正态常模假设下的检验。"""
    result=np.full((values.shape[1],2),np.nan)
    for j in range(values.shape[1]):
        z=values[np.isfinite(values[:,j]),j]
        if len(z)<10 or z.std(ddof=1)<=1e-12:
            continue
        result[j,0]=stats.ttest_1samp(z,0).pvalue
        chi=(len(z)-1)*z.var(ddof=1)
        result[j,1]=min(1.,2*min(stats.chi2.cdf(chi,len(z)-1),stats.chi2.sf(chi,len(z)-1)))
    return result


def marker_cell(folder,atlas):
    if not (folder/'完成.json').exists():
        raise ValueError(f'{OFFICIAL_NAME}全量特征未完成：{folder.name}')
    clinical=load_npz(folder/'临床协变量.npz')
    chunks={}
    for path in sorted(folder.glob('批次_*.npz')):
        batch=load_npz(path)
        for key,value in batch.items():
            if key=='anchor_subjects' or key.startswith('锚点_标记_'):
                chunks.setdefault(key,[]).append(value)
    data={key:np.concatenate(value) for key,value in chunks.items()}
    raw={key.removeprefix('锚点_标记_'):value for key,value in data.items() if key!='anchor_subjects'}
    matrix,labels=features(raw,atlas)
    subjects,cube=anchor_cube(data['anchor_subjects'],matrix)
    if not np.array_equal(subjects,clinical['subjects']):
        # loader遵循固定被试顺序，临床与已排序anchor_cube显式重排。
        order=[clinical['subjects'].tolist().index(s) for s in subjects]
        clinical={key:value[order] if key in ('subjects','values','valid') else value for key,value in clinical.items()}
    return {'subjects':subjects,'cube':cube,'mean':cube.mean(1),'labels':labels,'clinical':clinical}


def circuit_values(cube,labels,atlas):
    networks=atlas['对应网络'].to_numpy(str)
    rois=atlas['micro命名'].to_numpy(str)
    selections={
        'DMN':networks=='DMN',
        '扣带':np.char.startswith(rois,'Cingulum'),
        'FPN_图谱FN':networks=='FN',
        'SN':networks=='SN',
        'LN':networks=='LN',
        'SMN':networks=='SMN',
        'DAN':networks=='DAN',
        'VN':networks=='VN',
    }
    values,names=[],[]
    markers=list(dict.fromkeys(name for name,region in labels if region==rois[0]))
    for marker in markers:
        for circuit,select in selections.items():
            indices=[labels.index((marker,roi)) for roi in rois[select]]
            if indices:
                values.append(cube[:,:,indices].mean(-1))
                names.append((marker,circuit))
    return np.stack(values,-1),names


def analyze_reference(out,model,source,atlas):
    root=out/'中间产物/特征'
    def load(cohort,split):
        return marker_cell(root/f'{model}_{source}权重_{cohort}_仅共享人口学_{split}',atlas)
    train=load('HC','train')
    demo,valid,sites=native_covariates(train['clinical'])
    reference=DemographicReference.fit(demo,valid,sites)
    train_design,_=reference.transform(demo,valid,sites)
    coefficient,scale,ntrain=fit_gaussian_reference(train_design,train['mean'])
    labels=train['labels']
    cells={}
    for cohort,split in [(c,s) for c in ('HC','MDD') for s in ('train','val','test')]:
        cell=train if (cohort,split)==('HC','train') else load(cohort,split)
        if cell['labels']!=labels:
            raise ValueError('常模标记列语义不一致')
        cov,ok,site=native_covariates(cell['clinical'])
        design,known=reference.transform(cov,ok,site)
        z=normative_z(cell['cube'],design,coefficient,scale)
        cell.update(z=z,zmean=z.mean(1),icc=icc_absolute(z),raw_icc=icc_absolute(cell['cube']),
                    demo=cov,valid=known,sites=site)
        cells[(cohort,split)]=cell
    # HC-val与HC-test分别进行校准；不以test重新估计常模μ/σ。
    checks=[]
    pblocks=[]
    for split in ('val','test'):
        pblock=calibration_pvalues(cells[('HC',split)]['zmean'])
        pblocks.append(pblock)
    probabilities=np.stack(pblocks)
    q=np.full_like(probabilities,np.nan)
    finite=np.isfinite(probabilities)
    q[finite]=bh_fdr(probabilities[finite])
    negative_control_pass=np.isfinite(q).all((0,2)) & (q>=.05).all((0,2))
    for i,split in enumerate(('val','test')):
        cell=cells[('HC',split)]
        for j,label in enumerate(labels):
            z=cell['zmean'][:,j]
            observed=z[np.isfinite(z)]
            checks.append({'模型':model,'来源权重队列':source,'负控划分':split,'标记':label[0],'脑区或网络':label[1],
                           'n':len(observed),'均值z':np.mean(observed) if len(observed) else np.nan,
                           '标准差z':np.std(observed,ddof=1) if len(observed)>1 else np.nan,
                           '均值p':probabilities[i,j,0],'均值q':q[i,j,0],
                           '方差p':probabilities[i,j,1],'方差q':q[i,j,1],
                           '负控通过':bool(negative_control_pass[j])})
    hc,mdd=cells[('HC','test')],cells[('MDD','test')]
    gates=negative_control_pass&(hc['icc']>=.5)&(mdd['icc']>=.5)&(hc['raw_icc']>=.5)&(mdd['raw_icc']>=.5)
    prefix={'模型':model,'来源权重队列':source,'条件口径':'仅共享人口学'}
    x=np.r_[np.zeros(len(hc['subjects'])),np.ones(len(mdd['subjects']))]
    y=np.r_[hc['zmean'],mdd['zmean']]
    demo=np.r_[hc['demo'],mdd['demo']]
    valid=np.r_[hc['valid'],mdd['valid']]
    sites=np.r_[hc['sites'],mdd['sites']]
    group=inference_rows(x,y,valid,sites,demo,labels,gates,f'常模标记_{model}_{source}_组差')
    for j,row in enumerate(group):
        row.update(prefix,分析层级='标记常模',HC_ICC=hc['icc'][j],MDD_ICC=mdd['icc'][j],负控通过=bool(negative_control_pass[j]))
        if not negative_control_pass[j]: row['状态']='HC负控未通过_仅描述'
    fields=mdd['clinical']['fields'].tolist()
    index=fields.index('HAMD')
    score=mdd['clinical']['values'][:,index]
    score_valid=mdd['valid']&mdd['clinical']['valid'][:,index].astype(bool)
    clinical=inference_rows(score,mdd['zmean'],score_valid,mdd['sites'],mdd['demo'],labels,
                            negative_control_pass&(mdd['icc']>=.5)&(mdd['raw_icc']>=.5),f'常模标记_{model}_{source}_HAMD')
    for j,row in enumerate(clinical):
        row.update(prefix,分析层级='标记常模',MDD_ICC=mdd['icc'][j],负控通过=bool(negative_control_pass[j]))
        if not negative_control_pass[j]: row['状态']='HC负控未通过_仅描述'
    folder=out/'中间产物/常模'/f'{model}_{source}权重'
    folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/'HC训练参照.npz',coefficient=coefficient,scale=scale,ntrain=ntrain,
             labels=np.asarray(labels,str),train_sites=reference.sites,sexes=reference.sexes,
             age_mean=np.asarray(reference.age_mean),age_scale=np.asarray(reference.age_scale))
    reliability=[]
    circuit_train,circuit_labels=circuit_values(cells[('HC','train')]['z'],labels,atlas)
    circuit_mu=np.nanmean(circuit_train.mean(1),0)
    circuit_sigma=np.nanstd(circuit_train.mean(1),0,ddof=1)
    circuit_sigma=np.where(circuit_sigma>1e-12,circuit_sigma,np.nan)
    for (cohort,split),cell in cells.items():
        # 个体z与临床评分均仅写入gitignore目录。
        circuit,current_labels=circuit_values(cell['z'],labels,atlas)
        if current_labels!=circuit_labels:
            raise ValueError('电路列不一致')
        circuit=(circuit-circuit_mu)/circuit_sigma
        cell['circuit'],cell['circuit_icc']=circuit,icc_absolute(circuit)
        save_npz(folder/f'{cohort}_{split}_个体偏离.npz',subjects=cell['subjects'],z=cell['zmean'],
                 circuit=circuit.mean(1),circuit_icc=icc_absolute(circuit),
                 circuit_labels=np.asarray(circuit_labels,str),labels=np.asarray(labels,str),
                 icc=cell['icc'],raw_icc=cell['raw_icc'],negative_control_pass=negative_control_pass,known_site=cell['valid'])
        if split=='test':
            for j,label in enumerate(labels):
                reliability.append({**prefix,'目标队列':cohort,'标记':label[0],'脑区或网络':label[1],
                                    'ICC':cell['icc'][j],'负控通过':bool(negative_control_pass[j]),
                                    '通过门槛':bool(cell['icc'][j]>=.5 and cell['raw_icc'][j]>=.5 and negative_control_pass[j])})
    # 电路自身也必须通过负控和ICC，不能仅凭某个ROI过门槛就进入临床检验。
    cp=np.stack([calibration_pvalues(cells[('HC',s)]['circuit'].mean(1)) for s in ('val','test')])
    cq=np.full_like(cp,np.nan)
    finite=np.isfinite(cp)
    cq[finite]=bh_fdr(cp[finite])
    circuit_pass=np.isfinite(cq).all((0,2))&(cq>=.05).all((0,2))
    circuit_gate=circuit_pass&(hc['circuit_icc']>=.5)&(mdd['circuit_icc']>=.5)
    cg=inference_rows(x,np.r_[hc['circuit'].mean(1),mdd['circuit'].mean(1)],valid,sites,demo,
                      circuit_labels,circuit_gate,f'常模标记_{model}_{source}_电路组差')
    cc=inference_rows(score,mdd['circuit'].mean(1),score_valid,mdd['sites'],mdd['demo'],
                      circuit_labels,circuit_pass&(mdd['circuit_icc']>=.5),f'常模标记_{model}_{source}_电路HAMD')
    for rows in (cg,cc):
        for j,row in enumerate(rows):
            row.update(prefix,分析层级='电路分数',电路负控通过=bool(circuit_pass[j]),HC_ICC=hc['circuit_icc'][j],MDD_ICC=mdd['circuit_icc'][j])
    for i,split in enumerate(('val','test')):
        for j,label in enumerate(circuit_labels):
            observed=cells[('HC',split)]['circuit'].mean(1)[:,j]
            observed=observed[np.isfinite(observed)]
            checks.append({'模型':model,'来源权重队列':source,'负控划分':split,'分析层级':'电路分数',
                           '标记':label[0],'脑区或网络':label[1],'n':len(observed),
                           '均值z':np.mean(observed) if len(observed) else np.nan,
                           '标准差z':np.std(observed,ddof=1) if len(observed)>1 else np.nan,
                           '均值p':cp[i,j,0],'均值q':cq[i,j,0],'方差p':cp[i,j,1],'方差q':cq[i,j,1],
                           '负控通过':bool(circuit_pass[j])})
    for cohort in ('HC','MDD'):
        cell=cells[(cohort,'test')]
        for j,label in enumerate(circuit_labels):
            reliability.append({**prefix,'目标队列':cohort,'分析层级':'电路分数','标记':label[0],
                                '脑区或网络':label[1],'ICC':cell['circuit_icc'][j],
                                '负控通过':bool(circuit_pass[j]),
                                '通过门槛':bool(circuit_pass[j] and cell['circuit_icc'][j]>=.5)})
    # 和ROI检验保持一致的公开列；缺少另一队列ICC的原始临床行自动保留缺失。
    group.extend(cg)
    clinical.extend(cc)
    save_npz(folder/'电路训练尺度与门槛.npz',mu=circuit_mu,sigma=circuit_sigma,negative_control_pass=circuit_pass,
             labels=np.asarray(circuit_labels,str),HC_icc=hc['circuit_icc'],MDD_icc=mdd['circuit_icc'])
    dump(folder/'完成.json',{'HC_train人数':len(train['subjects']),'验证性标记数':int(gates.sum()),
                           '模型':model,'来源权重队列':source,'未知站点':'不外推；对应z保留缺失',
                           '假设':'线性高斯、同方差；HC-val/test均值及方差BH负控'})
    return checks,group,clinical,reliability


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--data_root',type=Path,default=None)
    ns=parser.parse_args()
    root=ns.out_dir.resolve()
    if ns.data_root is not None:
        atlas_path=Path(ns.data_root)/'AAL116.xlsx'
    else:
        feat_meta=next((root/'中间产物/特征').glob(f'{OFFICIAL_NAME}_HC权重_HC_*_test/身份.json'),None)
        if feat_meta is not None:
            atlas_path=Path(json.loads(feat_meta.read_text())['图谱路径']) if '图谱路径' in feat_meta.read_text() else default_data_root()/'AAL116.xlsx'
        else:
            identity=json.loads((root/'中间产物'/f'{OFFICIAL_NAME}_HC'/'身份_标记.json').read_text())
            atlas_path=Path(identity['真实数据目录']).parents[2]/'AAL116.xlsx'
    atlas=load_analysis_atlas(atlas_path)
    checks,groups,clinical,reliability=[],[],[],[]
    for model in (OFFICIAL_NAME,):
        for source in ('HC','MDD'):
            c,g,l,r=analyze_reference(root,model,source,atlas)
            checks.extend(c);groups.extend(g);clinical.extend(l);reliability.extend(r)
            print(f'[{model}/{source}] HC-train常模与独立test检验完成',flush=True)
    write_csv(root/'表格/常模参照负控.csv',checks)
    write_csv(root/'表格/常模偏离组间检验.csv',groups)
    write_csv(root/'表格/常模偏离临床关联.csv',clinical)
    write_csv(root/'表格/常模标记信度.csv',reliability)


if __name__=='__main__':
    main()
