# coding=utf-8
"""生成 P1-B 小规模试点的派生被试划分（实验自包含副本）。

以官方全量划分名单 ∩ 小规模影像队列重建名单，并与小规模目录登记的
subject_split_*.json 交叉校验（登记为名单时逐集合比对，登记为数量时比对数量）：
互斥、无重复、全覆盖。校验通过后写入实验目录 划分/，训练显式 --split_file 指向
副本。不修改用户数据目录。与 Token 化消融使用同一子集与同一推导规则，划分逐位一致。

用法（仓库根目录）：
    python results/模型优化/长程P1半自回归_20261114/复现代码/生成划分.py
"""
import argparse
import json
from pathlib import Path

MODES = {'pretrain': 'HC', 'finetune': 'MDD'}


def derive(full_root: Path, small_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode, group in MODES.items():
        full = json.loads((full_root / f'subject_split_{mode}.json').read_text(encoding='utf-8'))
        registered = json.loads((small_root / f'subject_split_{mode}.json').read_text(encoding='utf-8'))
        for key in ('train', 'val', 'test'):
            if not isinstance(full.get(key), list):
                raise ValueError(f'全量划分 {mode}/{key} 不是名单: {type(full.get(key))}')
        data_dir = small_root / 'AAL116_data' / 'Data' / group
        cohort = {p.name[len('ROISignals_'):-len('.npz')]
                  for p in data_dir.glob('ROISignals_*.npz')}
        parts = {key: sorted(set(full[key]) & cohort) for key in ('train', 'val', 'test')}
        union = set(parts['train']) | set(parts['val']) | set(parts['test'])
        if union != cohort:
            raise ValueError(f'{mode}: 交集未全覆盖队列，缺 {sorted(cohort - union)[:5]}，'
                             f'多 {sorted(union - cohort)[:5]}')
        for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
            overlap = set(parts[a]) & set(parts[b])
            if overlap:
                raise ValueError(f'{mode}: {a}∩{b} 非空: {sorted(overlap)[:5]}')
        counts = {key: len(parts[key]) for key in parts}
        for key in parts:
            reg = registered.get(key)
            if isinstance(reg, list):
                if set(reg) != set(parts[key]):
                    raise ValueError(f'{mode}/{key}: 登记名单与全量∩队列交集不一致，'
                                     f'差集={sorted(set(reg) ^ set(parts[key]))[:5]}')
            elif reg != counts[key]:
                raise ValueError(f'{mode}: 交集数量 {counts} 与小规模登记数量不一致')
        payload = {key: registered[key] for key in registered
                   if key not in ('train', 'val', 'test')}
        payload['derivation'] = ('官方全量划分名单 ∩ 小规模影像队列'
                                 f'（full={full_root}，small={small_root}）')
        payload.update(parts)
        out_path = out_dir / f'subject_split_{mode}.json'
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[{mode}] {group} 队列={len(cohort)} train/val/test='
              f'{counts["train"]}/{counts["val"]}/{counts["test"]} → {out_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full_root', default='/home/user/Neurotwin_data')
    parser.add_argument('--small_root',
                        default='/home/user/Neurotwin_data/AAL116_data/小规模数据_10pct')
    parser.add_argument('--out_dir',
                        default=str(Path(__file__).resolve().parents[1] / '划分'))
    args = parser.parse_args()
    derive(Path(args.full_root), Path(args.small_root), Path(args.out_dir))


if __name__ == '__main__':
    main()