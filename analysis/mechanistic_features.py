"""阶段2的四权重×双队列特征、常模标记和固定窗口提取。

目标队列使用自己的登记划分；条件编码逐字段映射到来源权重的冻结schema/statistics。
不把HC缺失的临床字段伪装成有效零值，不在目标队列重新拟合条件统计量。
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from analysis import next_point_eval as npe
from analysis.interpretability import (DEFAULT_OUT, check_metadata, checked_source, dump,
                                      load_npz, marker_arrays, save_npz)
from analysis.official_downstream import point
from analysis.official_inference import COHORTS, CONFIGS, checked_loader, load_official
from analysis.pathology_dynamics import anchor_cube, fc_edges
from main import forecast_batch
from model import ROOT, verify_checkpoint_hash
from utils.condition_schema import ConditionStats, file_sha256, schema_for

VIEWS = ('屏蔽评分', '仅共享人口学')
PROTOCOL = {
    '阶段': 2, '版本': 1, 'seed': 2024, '锚点': 8,
    '权重设计': '每份登记HC/MDD权重分别作用于两队列；每个权重内比较队列',
    '条件口径': {'屏蔽评分': 'HAMD/HAMA均视为缺失；临床预测口径',
                 '仅共享人口学': '仅Sex/Age/education有效；诊断与常模主口径'},
    '拟合边界': '参照/探针/状态只在train/val拟合；独立test只评估',
    '表征': 'history_tokens逐ROI时间池化、多尺度状态、相位表征、条件向量、A_eff/A_func、gate',
    'phase_raw': 'feature_proj输入的实部/虚部/幅值/reliability；相位以单位复数均值表示',
}


def target_loader(name, cohort, split, batch_size):
    """验证目标队列权重的划分身份，不误用来源权重的cohort哈希。"""
    cfg = json.loads(CONFIGS[name].read_text())
    weight = cfg['weights'][COHORTS[cohort]]
    path = ROOT / weight['path']
    verify_checkpoint_hash(path, weight['sha256'])
    saved = torch.load(path, map_location='cpu', weights_only=True)['config']
    args = SimpleNamespace(**saved['args'])
    args.data_root = str(ROOT / args.data_root)
    args.split_file = str(ROOT / args.split_file)
    args.num_workers, args.persistent_workers = 0, False
    args.eval_batch_size = batch_size
    loader, _, owner = checked_loader(args, saved['condition'], split)
    checked_source(args, owner, cohort)
    return loader, owner, args, saved['condition']


def mapped_condition(subjects, native_table, source_stats, view, device):
    if view not in VIEWS+('完整条件_描述性',):
        raise ValueError(f'未知条件口径：{view}')
    native, native_mask = native_table.align(subjects)
    names = [s.name for s in native_table.specs]
    specs = source_stats.specs
    values = np.full((len(subjects), len(specs)), np.nan, dtype=np.float32)
    mask = np.zeros_like(values, dtype=np.uint8)
    for j, spec in enumerate(specs):
        excluded = (spec.name in ('HAMD', 'HAMA') and view!='完整条件_描述性') or (view == '仅共享人口学' and j >= 3)
        if spec.name in names and not excluded:
            index = names.index(spec.name)
            values[:, j], mask[:, j] = native[:, index], native_mask[:, index]
    z, code = source_stats.encode(values, mask)
    return {'cond_z': torch.as_tensor(z, device=device, dtype=torch.float32),
            'cond_code': torch.as_tensor(code, device=device, dtype=torch.long),
            'cond_mask': torch.as_tensor(mask, device=device, dtype=torch.float32)}


@contextmanager
def raw_phase_hook(model):
    captured = []
    def capture(module, inputs):
        value = inputs[0]
        captured.append(value.detach().reshape(*value.shape[:-1], model.phase_forecast.modes, 4))
    handle = model.phase_forecast.feature_proj.register_forward_pre_hook(capture)
    try:
        yield captured
    finally:
        handle.remove()


def normalized_psd(value):
    x = value - value.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(x, axis=-1))[..., 1:] ** 2
    return power / np.maximum(power.sum(-1, keepdims=True), 1e-12)


def feature_arrays(history, target, pred, aux, phase):
    """每列语义固定，训练只保存被试均值，test保留标记锚点用于ICC。"""
    output = {}
    for key in ('history_tokens', 'multiscale_state', 'phase_features'):
        value = aux[key]
        if key == 'history_tokens':
            value = value.mean(2)
        elif key == 'phase_features':
            value = value.mean(2)
        output[key] = value.flatten(1).float().cpu().numpy()
    output['condition_embedding'] = aux['condition_embedding'].float().cpu().numpy()
    for key in ('A_eff', 'A_func'):
        graph = aux['sc_prior'][key].float().cpu().numpy()
        i, j = np.triu_indices(graph.shape[-1], 1)
        output[key] = graph[:, i, j]
    gate = aux['oscillation_gate'].mean(-1).float().cpu().numpy()
    output['oscillation_gate'] = gate
    phase = phase.float().cpu().numpy()
    amplitude = phase[..., 2]
    unit = phase[..., :2] / np.maximum(amplitude[..., None], 1e-12)
    output['原始相位幅值'] = amplitude.mean((2, 3))
    output['原始相位余弦'] = unit[..., 0].mean((2, 3))
    output['原始相位正弦'] = unit[..., 1].mean((2, 3))
    output['相位reliability'] = phase[..., 3].mean((2, 3))
    p, t = point(pred).float().cpu().numpy(), target.float().cpu().numpy()
    output['预测FC'] = fc_edges(p)
    output['真实历史FC'] = fc_edges(history[:, :, 0].float().cpu().numpy())
    marker = marker_arrays(history, pred, target)
    marker = {k: v for k, v in marker.items() if not k.endswith(('_censored', '右删失'))}
    marker['PSD形状偏离'] = np.abs(normalized_psd(p) - normalized_psd(t)).mean(-1)
    def full_fc(x):
        z = x-x.mean(-1, keepdims=True)
        z = z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
        return z @ z.swapaxes(-1,-2)
    marker['FC偏离'] = np.abs(full_fc(p)-full_fc(t)).sum(-1)/(p.shape[1]-1)
    marker['相位reliability'] = output['相位reliability']
    marker['oscillation_gate'] = gate
    output.update({'标记_' + key: value for key, value in marker.items()})
    return output


def extract_cell(model, source_args, source_bundle, identity, name, cohort, split, view, ns):
    loader, owner, target_args, target_bundle = target_loader(name, cohort, split, ns.batch_size)
    folder = ns.out_dir / '中间产物/阶段二/特征' / f'{name}_{identity["队列"]}权重_{cohort}_{view}_{split}'
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {**PROTOCOL, '来源权重': identity, '目标队列': cohort, 'split': split, '条件口径': view,
                '目标划分哈希': target_bundle['split_hash'], 'batch_size': ns.batch_size,
                '目标条件表SHA256': owner.base_dataset.condition_table.merged_sha256,
                '图谱SHA256': file_sha256(Path(target_args.data_root)/'AAL116.xlsx'),
                '代码SHA256': file_sha256(Path(__file__))}
    check_metadata(folder/'身份.json', protocol)
    if (folder/'完成.json').exists():
        return
    stats = ConditionStats.from_dict(schema_for(source_args.condition_group), source_bundle['stats'])
    chunks = defaultdict(list)
    for number,batch in enumerate(loader):
        path = folder/f'批次_{number:05d}.npz'
        if path.exists():
            data = load_npz(path)
            if not np.array_equal(data['anchor_subjects'], np.asarray(batch['subj_id'],str)) or not np.array_equal(data['cutoff'],batch['cutoff'].numpy()):
                raise ValueError('阶段2断点与目标队列固定锚点不一致')
        else:
            x,target,mask,_,_ = forecast_batch(batch,torch.device(ns.device))
            if not torch.all(mask > 0):
                raise ValueError('阶段2需要完整K64/H32窗口')
            condition = mapped_condition(batch['subj_id'],owner.base_dataset.condition_table,stats,view,ns.device)
            with torch.no_grad(), raw_phase_hook(model) as captured:
                pred,aux = model(x,condition=condition,return_tokens=True)
            if len(captured) != 1:
                raise ValueError('每次正式前向应恰好捕获一个原始相位特征')
            arrays = feature_arrays(x,target,pred,aux,captured[0])
            anchor_subjects = np.asarray(batch['subj_id'],str)
            subjects = np.unique(anchor_subjects)
            if any(np.sum(anchor_subjects==s)!=8 for s in subjects):
                raise ValueError('batch_size必须为8的倍数，且每个被试有完整8锚点')
            data = {key:np.stack([value[anchor_subjects==s].mean(0) for s in subjects])
                    for key,value in arrays.items()}
            data.update({'锚点_'+key:value for key,value in arrays.items() if key.startswith('标记_')})
            data['subjects'],data['anchor_subjects'],data['cutoff'] = subjects,anchor_subjects,batch['cutoff'].numpy()
            # 训练/验证窗口只供状态参照拟合；独立test窗口仅供冻结状态解评价。
            data['窗口_真实'] = torch.cat([x[:,:,0],target],-1).float().cpu().numpy()
            data['窗口_孪生'] = torch.cat([x[:,:,0],point(pred)],-1).float().cpu().numpy()
            save_npz(path,**data)
        # 训练表征仅保留每被试均值，避免在内存同时展开整个train的所有中间层。
        for key,value in data.items():
            if key not in ('anchor_subjects','cutoff') and not key.startswith(('窗口_','锚点_')):
                chunks[key].append(value)
        if number%32==0 or number==len(loader)-1:
            print(f'[{folder.name}] {number+1}/{len(loader)}',flush=True)
    merged = {key:np.concatenate(value) for key,value in chunks.items()}
    if len(np.unique(merged['subjects'])) != len(merged['subjects']):
        raise ValueError('被试跨批切分，不能直接合并被试均值')
    save_npz(folder/'被试特征.npz',**merged)
    table=owner.base_dataset.condition_table
    values,valid=table.align(merged['subjects'])
    save_npz(folder/'临床协变量.npz',subjects=merged['subjects'],values=values,valid=valid,
             fields=np.asarray([s.name for s in table.specs],str))
    dump(folder/'完成.json',{'被试数':len(merged['subjects']),'锚点数':len(loader.dataset),
                          '固定划分人数':len(getattr(owner,split+'_subjects'))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',required=True)
    parser.add_argument('--batch_size',type=int,default=32)
    parser.add_argument('--models',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    parser.add_argument('--source_cohorts',nargs='+',choices=list(COHORTS),default=list(COHORTS))
    parser.add_argument('--target_cohorts',nargs='+',choices=list(COHORTS),default=list(COHORTS))
    parser.add_argument('--splits',nargs='+',choices=['train','val','test'],default=['train','val','test'])
    parser.add_argument('--views',nargs='+',choices=VIEWS,default=list(VIEWS))
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    ns=parser.parse_args()
    if ns.batch_size < 8 or ns.batch_size%8:
        raise ValueError('batch_size必须为8的正整数倍')
    ns.out_dir=ns.out_dir.resolve()
    for name in ns.models:
        for source in ns.source_cohorts:
            model,args,bundle,identity=load_official(name,source,ns.device,ns.batch_size)
            for target in ns.target_cohorts:
                for split in ns.splits:
                    for view in ns.views:
                        extract_cell(model,args,bundle,identity,name,target,split,view,ns)
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__=='__main__':
    main()
