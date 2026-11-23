"""B5：当前正式权重的条件消融、个体输入敏感度与描述性临床关联。

每名测试被试取官方固定视图的首个完整H32锚点；不读取旧解释或健康参照缓存。
输入敏感度使用梯度×输入，不能与旧置换重要性数值混比。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader, Subset

from analysis.condition_usage import zero_condition
from analysis.next_point_eval import bh_fdr
from analysis.official_inference import COHORTS, CONFIGS, checked_loader, load_official
from main import forecast_batch
from model import ROOT
from utils.common import set_seed
from utils.condition_schema import file_sha256
from utils.dataloader import load_condition_table
from utils.site_subset import parse_site

DEFAULT_OUT = ROOT / 'results/下游分析/正式模型_20261116'


def point(pred: torch.Tensor) -> torch.Tensor:
    return pred[..., 1] if pred.ndim == 4 else pred


def partial_correlation(x: np.ndarray, y: np.ndarray, nuisance: np.ndarray) -> dict:
    """给定完整样本与干扰设计矩阵，双侧 t 检验的残差偏相关。"""
    rank = int(np.linalg.matrix_rank(nuisance))
    dof = len(x) - rank - 1
    rx = x - nuisance @ np.linalg.lstsq(nuisance, x, rcond=None)[0]
    ry = y - nuisance @ np.linalg.lstsq(nuisance, y, rcond=None)[0]
    if dof <= 0 or rx.std() <= 1e-12 or ry.std() <= 1e-12:
        return {'partial_r': None, 'p': None, 'dof': dof, '状态': '自由度不足或残差常量'}
    r = float(np.clip(np.corrcoef(rx, ry)[0, 1], -1, 1))
    t = r * np.sqrt(dof / max(1 - r * r, 1e-15))
    return {'partial_r': r, 'p': float(2 * stats.t.sf(abs(t), dof)), 'dof': dof, '状态': '可估计'}


def first_anchor_indices(view) -> list[int]:
    seen, selected = set(), []
    for index, (subject, _, _) in enumerate(view.tasks):
        if subject not in seen:
            selected.append(index)
            seen.add(subject)
    return selected


def infer_downstream(model, args, bundle: dict, identity: dict, device: str,
                     cache_dir: Path) -> dict:
    """同锚点原条件/全缺失；MDD额外屏蔽HAMD/HAMA，输入梯度不更新参数。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{identity["模型"]}_{identity["队列"]}'
    path, metadata = cache_dir / f'{stem}.npz', cache_dir / f'{stem}.json'
    protocol = {**identity, '锚点': '官方固定测试视图每被试首个完整H32锚点',
                '敏感度': 'H1–8 MAE对历史输入的abs(gradient*input)，每ROI沿64TR平均',
                '设备': device, '临床主口径': 'MDD同时屏蔽HAMD/HAMA条件后预测误差'}
    if path.exists():
        if json.loads(metadata.read_text(encoding='utf-8')) != protocol:
            raise ValueError(f'缓存身份不一致：{path}')
        with np.load(path) as saved:
            return {key: saved[key].copy() for key in saved.files}
    loader, _, _ = checked_loader(args, bundle, 'test')
    selected = Subset(loader.dataset, first_anchor_indices(loader.dataset))
    first = DataLoader(selected, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    chunks = {key: [] for key in ('subjects', 'cutoff', 'pred', 'pred_zero', 'pred_scores_masked',
                                  'target', 'mask', 'saliency')}
    # 字段布局唯一来源为条件schema，不从临床表列序猜测模型编码位置。
    from utils.condition_schema import schema_for
    fields = [spec.name for spec in schema_for(args.condition_group)]
    score_indices = [fields.index(name) for name in ('HAMD', 'HAMA')] if identity['队列'] == 'MDD' else []
    for number, batch in enumerate(first, 1):
        x, target, mask, anchor, cond = forecast_batch(batch, torch.device(device))
        x = x.detach().requires_grad_(True)
        pred = point(model(x, condition=cond)[0])
        short_loss = (pred[:, :, :8] - target[:, :, :8]).abs().mean((1, 2))
        gradient = torch.autograd.grad(short_loss.sum(), x)[0]
        saliency = (gradient * x).abs().mean((2, 3))
        with torch.no_grad():
            zero = point(model(x.detach(), condition=zero_condition(cond))[0])
            if score_indices:
                masked_cond = {key: value.clone() for key, value in cond.items()}
                for key in ('cond_z', 'cond_code', 'cond_mask'):
                    masked_cond[key][:, score_indices] = 0
                masked_pred = point(model(x.detach(), condition=masked_cond)[0])
            else:
                masked_pred = pred.detach()
        for key, value in [('pred', pred), ('pred_zero', zero), ('pred_scores_masked', masked_pred),
                           ('target', target), ('mask', mask), ('saliency', saliency)]:
            chunks[key].append(value.detach().float().cpu().numpy())
        chunks['subjects'].extend(map(str, batch['subj_id']))
        chunks['cutoff'].append(batch['cutoff'].numpy())
        print(f'[{stem}] 首锚点 {number}/{len(first)}', flush=True)
    data = {key: np.asarray(value, dtype=str) if key == 'subjects' else np.concatenate(value)
            for key, value in chunks.items()}
    if not np.all(data['mask'] > 0):
        raise ValueError('首锚点必须具有完整H32未来真值')
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(path)
    metadata.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return data


def clinical_rows(data: dict, model_name: str, table, networks: np.ndarray) -> list[dict]:
    columns = {spec.name: i for i, spec in enumerate(table.specs)}
    rows = []
    regions = [('全脑', np.ones(len(networks), bool)),
               *[(str(name), networks == name) for name in dict.fromkeys(networks)]]
    for score in ('HAMD', 'HAMA'):
        selected, values = [], []
        for i, subject in enumerate(data['subjects']):
            row = table.row_of_id.get(str(subject), -1)
            if row >= 0 and all(table.mask[row, columns[name]] for name in ('Age', 'Sex', score)):
                selected.append(i)
                values.append([table.values[row, columns[name]] for name in ('Age', 'Sex', score)])
        if not selected:
            raise ValueError(f'{score} 没有满足Age/Sex/评分完整的测试样本')
        v = np.asarray(values, dtype=float)
        sites = np.array([parse_site(data['subjects'][i]) for i in selected])
        design = np.column_stack([np.ones(len(v)), v[:, 0],
                                  *[(v[:, 1] == sex).astype(float) for sex in np.unique(v[:, 1])[1:]],
                                  *[(sites == site).astype(float) for site in np.unique(sites)[1:]]])
        for view, key in [('屏蔽评分条件', 'pred_scores_masked'), ('完整条件_描述性', 'pred')]:
            error = np.abs(data[key] - data['target'])[selected]
            for stage, bounds in [('H1_8', (0, 8)), ('H17_32', (16, 32))]:
                for network, which in regions:
                    outcome = error[:, which, bounds[0]:bounds[1]].mean((1, 2))
                    rows.append({'模型': model_name, '口径': view, '评分': score, '阶段': stage, '网络': network,
                                 'n': len(v), 'n_排除': len(data['subjects']) - len(v),
                                 '站点数': len(np.unique(sites)),
                                 **partial_correlation(v[:, 2], outcome, design)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ns = parser.parse_args()
    out = ns.out_dir.resolve()
    for sub in ('中间产物', '表格'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    identities, usage, roi_rows, clinical = [], [], [], []
    alignment = {}
    for name in CONFIGS:
        for cohort in COHORTS:
            model, args, bundle, identity = load_official(name, cohort, ns.device, ns.batch_size)
            set_seed(args.seed)
            atlas_path = Path(args.data_root) / 'AAL116.xlsx'
            atlas = pd.read_excel(atlas_path)
            networks = atlas['对应网络'].to_numpy()
            if len(networks) != args.num_rois:
                raise ValueError('图谱ROI数量不匹配')
            identity['图谱SHA256'] = file_sha256(atlas_path)
            data = infer_downstream(model, args, bundle, identity, ns.device, out / '中间产物')
            if cohort in alignment:
                ref = alignment[cohort]
                if not all(np.array_equal(data[key], ref[key]) for key in ('subjects', 'cutoff', 'target', 'mask')):
                    raise ValueError('两份正式模型的被试、锚点或真值未对齐')
            else:
                alignment[cohort] = {key: data[key] for key in ('subjects', 'cutoff', 'target', 'mask')}
            identities.append({**identity, '测试被试数': len(data['subjects'])})
            for stage, lo, hi in [('H1_8', 0, 8), ('H17_32', 16, 32)]:
                dp = np.abs(data['pred'][:, :, lo:hi] - data['pred_zero'][:, :, lo:hi]).mean((1, 2))
                full_mae = np.abs(data['pred'][:, :, lo:hi] - data['target'][:, :, lo:hi]).mean((1, 2))
                zero_mae = np.abs(data['pred_zero'][:, :, lo:hi] - data['target'][:, :, lo:hi]).mean((1, 2))
                usage.append({'模型': name, '队列': cohort, '阶段': stage, '被试数': len(dp),
                              '条件输出改变量_均值': float(dp.mean()), '条件输出改变量_中位数': float(np.median(dp)),
                              '完整条件MAE': float(full_mae.mean()), '全缺失条件MAE': float(zero_mae.mean()),
                              '完整减全缺失MAE': float((full_mae - zero_mae).mean())})
            saliency = data['saliency']
            # 归一化仅用于跨ROI相对份额；绝对值也报告，防止把近零梯度解释成强重要性。
            totals = saliency.sum(1, keepdims=True)
            shares = np.divide(saliency, totals, out=np.zeros_like(saliency), where=totals > 0)
            for roi in range(args.num_rois):
                roi_rows.append({'模型': name, '队列': cohort, 'ROI编号': roi + 1,
                                 'ROI名称': str(atlas.iloc[roi]['micro命名']), '网络': str(networks[roi]),
                                 '被试数': len(saliency), '梯度乘输入_均值': float(saliency[:, roi].mean()),
                                 '梯度乘输入_中位数': float(np.median(saliency[:, roi])),
                                 '相对份额_均值': float(shares[:, roi].mean()),
                                 '个体首位占比': float((saliency.argmax(1) == roi).mean())})
            if cohort == 'MDD':
                table = load_condition_table(args.data_root, args.condition_file or args.clinical_file, 'mdd8')
                identities[-1]['临床表SHA256'] = table.merged_sha256
                clinical.extend(clinical_rows(data, name, table, networks))
            del model, data
    # 主口径与条件直接含评分的描述性口径分别作为FDR检验族，各含两模型/两评分/两阶段/8区域。
    for view in ('屏蔽评分条件', '完整条件_描述性'):
        valid = [row for row in clinical if row['口径'] == view and row['p'] is not None]
        for row, q in zip(valid, bh_fdr([row['p'] for row in valid])):
            row['q_BH'] = float(q)
        for row in clinical:
            if row['口径'] == view:
                row.setdefault('q_BH', None)
    write_csv(out / '表格/条件使用量.csv', usage)
    write_csv(out / '表格/输入ROI敏感度.csv', roi_rows)
    write_csv(out / '表格/临床评分偏相关.csv', clinical)
    payload = {'协议': '测试集首个固定完整H32锚点；无反馈；不重训', '权重与来源': identities,
               '条件使用量': usage, '临床关联': clinical,
               'FDR检验族': '屏蔽评分条件与完整条件各自跨2模型×2评分×2阶段×8区域校正',
               '输入敏感度': '个体H1–8 MAE对历史的abs(gradient*input)，仅描述性，不是旧置换重要性复现',
               '未复现': '旧健康参照z评分、HC负控与配对病理检验、旧全ROI置换实验；不据本分析给出病理偏离结论'}
    (out / '下游评价汇总.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    write_report(ROOT / '废弃方案与文件/docs/分析结果/正式模型下游复核_20261116.md', payload, roi_rows)
    print(f'完成：{out}', flush=True)


def write_report(path: Path, payload: dict, roi_rows: list[dict]) -> None:
    primary = [row for row in payload['临床关联'] if row['口径'] == '屏蔽评分条件']
    significant = [row for row in primary if row['q_BH'] is not None and row['q_BH'] < .05]
    lines = ['# 正式模型下游复核（2026-11-16）', '',
             '当前 P0 与概率分段保真权重均重新计算了条件消融、个体输入敏感度及临床评分与预测误差的关联。'
             '每名可评价测试被试取官方固定视图的首个完整 H32 锚点，模型间被试、锚点、真值逐项对齐。', '',
             f'临床主口径同时屏蔽 HAMD/HAMA 输入后计算预测误差，Age、Sex及站点调整后，'
             f'{len(primary)} 项偏相关检验中 {len(significant)} 项达到 BH q<0.05。'
             '这些是描述性误差关联，不是临床评分预测能力、病理标志物或因果证据。', '',
             '## 条件通路的输出改变量', '',
             '全缺失编码为连续值0、类别Unknown(0)、mask0；条件输出改变量是同一历史和锚点的两次预测绝对差。'
             '完整减全缺失 MAE 为负表示完整条件下该项点误差较低；该对照不隔离单一临床变量的作用。', '',
             '| 模型 | 队列 | 人数 | 阶段 | 输出改变量均值 | 完整条件MAE | 全缺失MAE | 完整减全缺失MAE |',
             '|---|---|---|---|---|---|---|---|']
    for row in payload['条件使用量']:
        lines.append(f'| {row["模型"]} | {row["队列"]} | {row["被试数"]} | {row["阶段"]} | '
                     f'{row["条件输出改变量_均值"]:.6f} | {row["完整条件MAE"]:.4f} | {row["全缺失条件MAE"]:.4f} | {row["完整减全缺失MAE"]:.6f} |')
    lines += ['', '两个模型的条件通路均产生非零输出变化，但本次首锚点 MAE 收益随队列和阶段不同，'
              '不能据此声称条件注入普遍提高点精度。这里没有对消融差值进行显著性检验。', '',
              '## 个体输入 ROI 敏感度', '',
              '逐被试计算 H1–8 MAE 对 64 TR 历史的梯度乘输入绝对值，沿时间平均后得到 116 个 ROI 分数，'
              '再跨被试等权汇总。以下列出平均相对份额前三 ROI；绝对分数、个体首位占比和全部 ROI 见表格。'
              '梯度沿模型现有可微路径计算，会受输入尺度、相关输入和分段非线性影响，不是因果贡献。'
              '该方法不同于旧全 ROI 置换；两者数值不能混比。', '',
              '| 模型 | 队列 | 平均相对份额前三ROI |', '|---|---|---|']
    for name in CONFIGS:
        for cohort in COHORTS:
            selected = sorted([r for r in roi_rows if (r['模型'], r['队列']) == (name, cohort)],
                              key=lambda row: row['相对份额_均值'], reverse=True)[:3]
            values = '；'.join(f'{r["ROI名称"]} ({r["相对份额_均值"]:.2%})' for r in selected)
            lines.append(f'| {name} | {cohort} | {values} |')
    lines += ['', '均匀分配时每个 ROI 的份额约为0.86%；本次没有进行ROI差异显著性检验或排名稳定性验证。', '',
              '## 临床关联的口径与限制', '',
              'HAMD、HAMA 分别与全脑及7网络的 H1–8/H17–32 ROI 平均绝对预测误差做完整病例偏相关，'
              '控制截距、Age、Sex类别及站点固定效应。缺少任一所需字段的样本不插补，人数与排除数逐项报告。'
              '沿用项目条件schema的缺失语义，不自行按评分范围修改有效性。', '',
              '主口径在前向时同时屏蔽两个评分条件，避免把评分直接输入产生的数值依赖当作关联证据。'
              '完整条件口径单独保留为描述性对照。主口径与完整条件各自跨两模型、两评分、两阶段、全脑加7网络做BH校正；'
              '每族最多64项。即使屏蔽输入，模型仍曾在训练中使用评分条件，这不构成独立临床验证。', '']
    for score in ('HAMD', 'HAMA'):
        row = next(r for r in primary if r['评分'] == score)
        lines += [f'{score} 完整病例 {row["n"]} 人、排除 {row["n_排除"]} 人，覆盖 {row["站点数"]} 个站点。', '']
    lines += ['HAMD 与 HAMA 的有效人群不同，尤其 HAMA 缺失较多；未显著结果不能直接推广到缺失评分人群。', '']
    if significant:
        lines += ['| 模型 | 评分 | 阶段 | 区域 | n | 偏相关r | BH q |', '|---|---|---|---|---|---|---|']
        for row in significant:
            lines.append(f'| {row["模型"]} | {row["评分"]} | {row["阶段"]} | {row["网络"]} | {row["n"]} | {row["partial_r"]:.4f} | {row["q_BH"]:.4f} |')
        lines.append('')
    else:
        lines += ['主口径未发现 BH q<0.05 的关联；这不证明不存在关联，也不等于模型未使用临床条件。', '']
    lines += ['此分析没有重建旧健康参照 z 评分、HC 负控、站点匹配病理检验或旧全 ROI 置换缓存，'
              '不将旧病理结论重新标注为当前模型结论。单锚点设计也不能替代全扫描、多锚点稳定性验证。'
              '输入敏感度是在测试误差上计算的解释量，不参与权重选择或参数更新。多 seed 按用户要求暂跳过。', '',
              '## 来源与复现', '',
              '- [条件使用量](../../results/下游分析/正式模型_20261116/表格/条件使用量.csv)',
              '- [全部ROI敏感度](../../results/下游分析/正式模型_20261116/表格/输入ROI敏感度.csv)',
              '- [临床偏相关及样本数](../../results/下游分析/正式模型_20261116/表格/临床评分偏相关.csv)',
              '- [完整汇总与权重来源](../../results/下游分析/正式模型_20261116/下游评价汇总.json)', '',
              '```bash', f'python -m analysis.official_downstream --device {payload["权重与来源"][0]["运行设备"]}', '```', '',
              '四份权重经当前正式配置SHA256及契约校验，数据源、固定划分、条件训练统计量与随机种子沿用权重元数据。'
              '个体缓存及被试标识仅写入被gitignore排除的中间产物目录。公开汇总不含逐被试标识或评分。'
              f'本次使用{payload["权重与来源"][0]["运行设备"]}，不训练、不改正式输出协议。', '']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
