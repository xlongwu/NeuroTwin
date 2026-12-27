"""Hansen 公开分子图谱在 AAL78 的空间检验。输入为原始 PET_nifti_images 目录。"""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from brainsmash.mapgen.base import Base
from scipy.spatial.distance import cdist
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata, zscore
from statsmodels.stats.multitest import multipletests
from analysis.aal_atlas import load_analysis_atlas, atlas_anatomical_masks
from analysis.perturbation_report import aal_coordinates, moran_surrogates

# Hansen make_receptor_matrix.py；Spreng 的 3 人图无体积版，另两张 VAChT 已为总和。
TRACERS = ['5HT1a_way_hc36','5HT1b_p943_hc22','5HT1b_p943_hc65','5HT2a_cimbi_hc29',
           '5HT4_sb20_hc59','5HT6_gsk_hc30','5HTT_dasb_hc100','A4B2_flubatine_hc30',
           'CB1_omar_hc77','D1_SCH23390_hc13','D2_flb457_hc37','D2_flb457_hc55',
           'DAT_fpcit_hc174','GABAa-bz_flumazenil_hc16','H3_cban_hc8','M1_lsn_hc24',
           'mGluR5_abp_hc22','mGluR5_abp_hc28','mGluR5_abp_hc73','MU_carfentanil_hc204',
           'NAT_MRB_hc77','NMDA_ge179_hc29','VAChT_feobv_hc4','VAChT_feobv_hc5','VAChT_feobv_hc18']


def parcellate(folder, atlas, maps):
    from nilearn.datasets import fetch_atlas_aal
    ref = fetch_atlas_aal(version='SPM12',verbose=0)
    lut = dict(zip(ref.labels,map(int,ref.indices)))
    image = nib.load(maps)
    vol = np.asarray(image.dataobj)
    vox = [np.argwhere(vol==lut[k]) for k in atlas['micro命名']]
    points = nib.affines.apply_affine(image.affine,np.vstack(vox))
    ends = np.cumsum([len(v) for v in vox])[:-1]
    receptors, quality = {}, []
    for key in TRACERS:
        path, = folder.glob(key+'_*.nii*')
        img = nib.load(path)
        coords = nib.affines.apply_affine(np.linalg.inv(img.affine),points)
        values = map_coordinates(img.get_fdata().squeeze(),coords.T,order=1,cval=np.nan)
        blocks = np.split(values,ends)
        means = np.array([np.nanmean(v) for v in blocks])
        if not np.isfinite(means).all() or means.std()==0:
            raise ValueError(f'{path.name} 皮层分区缺失或常量')
        quality.append(dict(来源=path.name,最小有限体素占比=min(np.isfinite(v).mean() for v in blocks),
                            全零分区数=sum(np.all(v==0) for v in blocks)))
        name = key.split('_')[0]
        weight = 1 if '_sum' in path.name else int(key.split('_hc')[1])
        receptors[name] = receptors.get(name,0)+weight*zscore(means)
    return pd.DataFrame({k:zscore(v) for k,v in receptors.items()},index=atlas['micro命名']),quality


def dominance(x,y):
    """随机排列的逐步调整 R² 增量，QR 一次得到各前缀投影。"""
    rng = np.random.default_rng(2024)
    n,p = x.shape
    values = np.zeros((4096,p))
    for row in values:
        idx = rng.permutation(p)
        q,_ = np.linalg.qr(x[:,idx])
        r2 = np.cumsum((q.T@y)**2)/n
        row[idx] = np.diff(np.r_[0,1-(1-r2)*(n-1)/(n-1-np.arange(1,p+1))])
    return values.mean(0)


def decode(out, root, folder):
    atlas = load_analysis_atlas(root/'AAL116.xlsx')
    coords, maps = aal_coordinates(atlas)
    mask = atlas_anatomical_masks(atlas)['AAL78_cortical']
    pet, quality = parcellate(folder,atlas[mask],maps)
    tables = out/'表格'
    pd.DataFrame(quality).to_csv(tables/'外部解码_图谱覆盖.csv',index=False)
    pet.to_csv(tables/'外部解码_皮层分区受体标准值.csv')
    norm = pd.read_csv(next(tables.glob('阶段2*组间检验_网络*')))
    npi = pd.read_csv(next(tables.glob('阶段3*节点拓扑*')))
    norm = norm[norm.分析口径=='主口径_全量控FD']
    results = []
    for source in ('HC','MDD'):
        for marker in ('SVR','结构化方差','局灶方差','Receiver_绝对接收'):
            data = npi if marker.startswith('Receiver') else norm
            d = data[(data.来源权重==source)&(data.标记==marker)].set_index('脑区或网络').loc[pet.index]
            keep = (d.状态=='验证性') & d.偏相关r.notna()
            x = zscore(pet.loc[keep].to_numpy())
            y = zscore(d.loc[keep,'偏相关r'].to_numpy())
            loc = coords[mask][keep]
            n = len(y)
            if n <= x.shape[1]+1:
                raise ValueError('通过门控的分区不足')
            ranks = zscore(rankdata(x,axis=0))
            rho = zscore(rankdata(y))@ranks/n
            inc = dominance(x,y)
            bs = Base(x=y,D=cdist(loc,loc),seed=2024)(n=5000,batch_size=50)
            ms,_ = moran_surrogates(y,loc)
            def prob(null):
                sim = zscore(rankdata(null,axis=1),axis=1)@ranks/n
                return (1+(abs(sim)>=abs(rho)-1e-12).sum(0))/(len(null)+1)
            for rec,r,p,m,v in zip(pet.columns,rho,prob(bs),prob(ms),inc):
                results.append(dict(权重=source,标记=marker,皮层区数=n,受体=rec,rho=r,
                                    BrainSMASH_p=p,MSR_p=m,调整R2增量=v))
            print(source,marker,n,flush=True)
    frame = pd.DataFrame(results)
    for name in ('BrainSMASH','MSR'):
        frame[name+'_q'] = multipletests(frame[name+'_p'],method='fdr_bh')[1]
    frame.to_csv(tables/'外部解码_双空间零模型与受体优势度.csv',index=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('data_root','out_dir','pet_dir'):
        p.add_argument('--'+arg,type=Path,required=True)
    args = p.parse_args()
    decode(args.out_dir,args.data_root,args.pet_dir)
