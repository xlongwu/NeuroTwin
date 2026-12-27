"""以逐锚点网络有向流重审阶段3的信度门槛及代理回路。"""
import argparse
from pathlib import Path
import numpy as np
from analysis.aal_atlas import load_analysis_atlas,rtms_proxy_indices
from analysis.clinical_stratification import read_cube,anchor_cube,inference,write_fdr
from analysis.npi_perturbation import RSN_NETWORKS


def network_cube(folder,atlas):
    ids,ec,half = read_cube(folder,['subjects','ec_h1_8','half_life'])
    nets = atlas.对应网络.to_numpy()
    cols = {}
    for a in RSN_NETWORKS:
        for b in RSN_NETWORKS:
            mask = (nets[:,None]==a)&(nets[None,:]==b)&~np.eye(116,dtype=bool)
            name = f'{a}→{b}'
            cols[name] = ec[:,mask].mean(1)
            cols['绝对_'+name] = abs(cols[name])
    for i,a in enumerate(RSN_NETWORKS):
        for b in RSN_NETWORKS[i+1:]:
            for prefix in ('','绝对_'):
                cols[prefix+f'净流_{a}→{b}'] = cols[prefix+f'{a}→{b}']-cols[prefix+f'{b}→{a}']
    proxy = rtms_proxy_indices(atlas)
    cols['左额中回→vmPFC_vACC'] = ec[:,proxy['Frontal_Mid_L'][0],proxy['vmPFC_vACC']].mean(1)
    cols['全脑半衰期'] = np.nanmean(half,1)
    subjects,cube = anchor_cube(ids,np.column_stack(list(cols.values())))
    return subjects,cube,list(cols)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root',type=Path,required=True)
    parser.add_argument('--out_dir',type=Path,required=True)
    ns = parser.parse_args()
    atlas = load_analysis_atlas(ns.data_root/'AAL116.xlsx')
    frames = []
    for source in ('HC','MDD'):
        results = [network_cube(ns.out_dir/'中间产物/阶段3_NPI有效连接'/f'正式概率方案_{source}权重_{c}',atlas)
                   for c in ('HC','MDD')]
        ids,cubes,names = zip(*results)
        frame = inference(ids,cubes,names[0],ns.data_root,source,False)
        for group,cube in zip(('HC','MDD'),cubes):
            frame[group+'均值'] = frame.指标.map(dict(zip(names[0],cube.mean((0,1)))))
        frames.append(frame[frame.口径=='全量'].copy())
        frames.extend(frame[frame.口径==s].drop(columns=['HC均值','MDD均值']) for s in ('低头动','TR2秒'))
    write_fdr(frames,ns.out_dir/'表格/NPI网络有向流与代理回路_逐锚点复核.csv')
