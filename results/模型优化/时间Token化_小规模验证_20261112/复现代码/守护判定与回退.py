# coding=utf-8
"""守护判定与 A+C 回退（须在主流水线结束后运行）。

读 表格/验证指标对比.csv：若 B 或 BC 任一阶段守护判定为"不通过"
（H1–8 MAE 相对对照退化 >5%），按已批准消融顺序补跑 AC 臂两阶段，
然后重新汇总。主流水线未结束时拒绝执行，避免 GPU 竞争。

用法（仓库根目录）：
    python results/模型优化/时间Token化_小规模验证_20261112/复现代码/守护判定与回退.py [--dry-run]
"""
import csv
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[2]


def main():
    dry_run = '--dry-run' in sys.argv
    master_log = EXP / '主控.log'
    if not master_log.is_file() or '流水线结束' not in master_log.read_text(encoding='utf-8', errors='ignore'):
        raise SystemExit('主流水线尚未结束（主控.log 无"流水线结束"），拒绝启动回退以避免 GPU 竞争。')
    csv_path = EXP / '表格' / '验证指标对比.csv'
    if not csv_path.is_file():
        raise SystemExit(f'缺少 {csv_path}，请先运行 汇总指标.py')
    with csv_path.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    failed = [r for r in rows if r['实验臂'] in ('B', 'BC') and r['守护判定'] == '不通过']
    if not failed:
        print('守护判定：B/BC 全部通过，无需 A+C 回退。')
        return
    for r in failed:
        print(f"触发回退：{r['实验臂']}_{r['阶段']} H1_8_MAE 相对对照 {r['H1_8_MAE相对对照变化']}")
    if dry_run:
        print('[dry-run] 不启动训练。')
        return
    subprocess.run(['bash', str(ROOT / 'scripts' / 'run_patch_tokenization_small.sh'), 'AC'],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(EXP / '复现代码' / '汇总指标.py')], cwd=ROOT, check=True)
    print('A+C 回退完成，汇总已更新。')


if __name__ == '__main__':
    main()