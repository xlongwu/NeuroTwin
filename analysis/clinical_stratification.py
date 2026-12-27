"""固定测试集临床分层及扫内信度门控，复用站点内置换与 bootstrap。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
from analysis.metadata_registry import load_subject_metadata,align_subject_metadata
from analysis.aal_atlas import load_analysis_atlas,atlas_anatomical_masks
from analysis.pathology_dynamics import anchor_cube,icc_absolute,site_permutation,bootstrap_partial_r
from analysis.normative_subtyping import build_nuisance_design
from utils.site_subset import parse_site


def read_cube(folder, keys):
    chunks = []
    for path in sorted(folder.glob('批次_*.npz')):
        with np.load(path) as batch:
            chunks.append([batch[k] for k in keys])
    return [np.concatenate(c) for c in zip(*chunks)]


def inputs(out, root, source, cohort, work):
    src = out/'中间产物/特征'/f'正式概率方案_{source}权重_{cohort}_仅共享人口学_test'
    metrics = ['NLL','SVR','局灶方差','结构化方差','马氏_网络子空间','马氏_局灶正交',
               '振子阻尼均值','振子主频Hz均值','Slow5占比','Slow4占比']
    ids,*data = read_cube(src,['anchor_subjects']+['锚点_标记_'+k for k in metrics])
    atlas = load_analysis_atlas(root/'AAL116.xlsx')
    masks = atlas_anatomical_masks(atlas)
    regions = {'DMN皮层':(atlas.对应网络=='DMN').values & masks['AAL78_cortical'],
               '皮层下':masks['AAL12_subcortical'],'SMN皮层':(atlas.对应网络=='SMN').values & masks['AAL78_cortical']}
    vals = {name:x.mean(1) for name,x in zip(metrics,data)}
    for band,x in zip(('Slow5','Slow4'),data[-2:]):
        for reg,mask in regions.items():
            vals[band+'_'+reg] = x[:,mask].mean(1)
    for ref in ('皮层下','SMN皮层'):
        vals['频带交互_DMN减'+ref] = (vals['Slow5_DMN皮层']-vals['Slow5_'+ref]
                                      -vals['Slow4_DMN皮层']+vals['Slow4_'+ref])
    subjects,cube = anchor_cube(ids,np.column_stack(list(vals.values())))
    names = list(vals)
    if source=='HC':
        state = np.load(work/f'{cohort}.npz')
        np.testing.assert_array_equal(subjects,state['subjects'])
        cube = np.concatenate([cube,state['cube']],2)
        names += list(state['names'])
    return subjects,cube,names


def phenotypes(ids,root):
    raw = load_subject_metadata(root)
    meta = align_subject_metadata(ids,raw)
    # V1 的 -1 表示否，metadata_registry 清理负值前应按原码区分 -9999。
    from analysis.metadata_registry import resolve_metadata_csv
    original = align_subject_metadata(ids,pd.read_csv(resolve_metadata_csv(root),low_memory=False))
    for col in ('FirstEpisode','OnMedication'):
        v1 = original.Version=='V1'
        meta.loc[v1,col] = original.loc[v1,col].map({1:1,-1:0})
        meta.loc[~v1,col] = original.loc[~v1,col].map({1:1,0:0})
    meta['site'] = [parse_site(s) for s in ids]
    return meta


def contrasts(meta,group,clinical):
    yield 'MDD与HC',group,[],False
    if not clinical:
        return
    ep,med,dur = meta.FirstEpisode.values,meta.OnMedication.values,meta.IllnessDuration_Months.values
    fedn = (ep==1)&(med==0)&(meta.EverMedication.values==0)&(group==1)
    recurrent = (ep==0)&(group==1)
    yield '严格FEDN与HC',np.where(fedn,1,np.where(group==0,0,np.nan)),[],False
    yield '复发与HC',np.where(recurrent,1,np.where(group==0,0,np.nan)),[],False
    yield '复发与严格FEDN',np.where(recurrent,1,np.where(fedn,0,np.nan)),[],False
    yield '当前用药与未用药',np.where(group==1,med,np.nan),[ep,dur],False
    for label,v in [('病程月数',dur),('HAMD17',meta.HAMD17_Total),('HAMA',meta.HAMA_Total)]:
        yield label,np.where(group==1,v,np.nan),[],label=='病程月数'


def inference(ids,cubes,names,root,source,clinical=True):
    meta = phenotypes(np.concatenate(ids),root)
    group = np.repeat([0,1],list(map(len,ids)))
    icc = np.stack([icc_absolute(c) for c in cubes])
    y = np.concatenate(cubes).mean(1)
    age,sex,fd,sites = (meta[c].values for c in ('Age','Sex','Mean_FD_Jenkinson','site'))
    rows = []
    for label,x,extra,ranks in contrasts(meta,group,clinical):
        for sample,take in [('全量',np.ones(len(y),bool)),('TR2秒',meta.Is_TR_2s.values),('低头动',fd<=.2)]:
            ok = take & np.isfinite(np.column_stack([age,sex,fd,x,*extra])).all(1)
            design = build_nuisance_design(age[ok],sex[ok],sites[ok],fd[ok])
            if extra:
                design = np.column_stack([design,*[v[ok] for v in extra]])
            valid = (icc>=.5).all(0)&np.isfinite(y[ok]).all(0)
            if label!='MDD与HC':
                valid &= np.isin(names,['NLL','SVR','局灶方差','结构化方差','马氏_网络子空间','马氏_局灶正交'])
            stats = np.full((len(names),4),np.nan)
            if valid.any():
                a,b = x[ok],y[ok][:,valid]
                if ranks:
                    a,b = rankdata(a),rankdata(b,axis=0)
                test = site_permutation(a,b,design,sites[ok])
                lo,hi = bootstrap_partial_r(a,b,design,sites[ok])
                stats[valid] = np.column_stack([test['r'],lo,hi,test['p']])
            for j,key in enumerate(names):
                if label!='MDD与HC' and not valid[j]:
                    continue
                r,lo,hi,p = stats[j]
                rows.append(dict(权重=source,比较=label,口径=sample,指标=key,n=int(ok.sum()),
                                 站点数=len(set(sites[ok])),HC_ICC=icc[0,j],MDD_ICC=icc[1,j],
                                 偏相关=r,下限=lo,上限=hi,p=p))
    return pd.DataFrame(rows)


def write_fdr(frames,path):
    data = pd.concat(frames,ignore_index=True)
    for _,g in data.dropna(subset=['p']).groupby('口径'):
        data.loc[g.index,'q'] = multipletests(g.p,method='fdr_bh')[1]
    data.to_csv(path,index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data_root','out_dir','work'):
        parser.add_argument('--'+key,type=Path,required=True)
    ns = parser.parse_args()
    frames,means = [],[]
    for src in ('HC','MDD'):
        ids,cubes,names = zip(*(inputs(ns.out_dir,ns.data_root,src,c,ns.work) for c in ('HC','MDD')))
        assert names[0]==names[1] and list(map(len,ids))==[218,251]
        frames.append(inference(ids,cubes,names[0],ns.data_root,src))
        for group,cube in zip(('HC','MDD'),cubes):
            for name,mu,sig in zip(names[0],cube.mean((0,1)),cube.mean(1).std(0,ddof=1)):
                means.append(dict(权重=src,队列=group,指标=name,均值=mu,标准差=sig))
        print(src,flush=True)
    write_fdr(frames,ns.out_dir/'表格/临床分层与动力学几何_门控及敏感性.csv')
    pd.DataFrame(means).to_csv(ns.out_dir/'表格/小波分区与动力学几何_描述统计.csv',index=False)
