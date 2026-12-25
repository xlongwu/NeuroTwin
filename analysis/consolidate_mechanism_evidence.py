# coding=utf-8
"""Consolidate Q1-Q3 mechanism evidence & augment missing BH-FDR q-values for calibrated normative audit.

Reads existing verified archived artifacts (never overwrites historical directories!) and writes
curated, FDR-augmented tables and a concise evidence index to:
  results/NeuroTwin_V9_最终验证/机制与可解释性分析/
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.prob_eval import _bh_fdr

ROOT = Path(__file__).resolve().parents[1]
LOCAL_OSC_RESULTS_DIR = ROOT / 'results/Astra消融_E3_局域复振子'
OUT_DIR = ROOT / 'results/NeuroTwin_V9_最终验证/机制与可解释性分析'


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def augment_q3_fdr(tables_dir: Path) -> dict:
    summary = {}
    # 1. Q3_校准前后常模偏离对比.csv: 7 tests per model (lag1/2 ΔPLS, M6/M2/M3 freq, DMN SVR, OscRho mean)
    src_dev = LOCAL_OSC_RESULTS_DIR / 'Q3校准前后复核_A-E3-Cal/表格/Q3_校准前后常模偏离对比.csv'
    if src_dev.is_file():
        df = pd.read_csv(src_dev)
        out_parts = []
        for model_name, sub in df.groupby('模型', sort=False):
            sub = sub.copy()
            sub['q_perm_7'] = _bh_fdr(sub['p_perm'].to_numpy(float))
            sub['TR2s_q_7'] = _bh_fdr(sub['TR2s_p'].to_numpy(float))
            sub['低头动_q_7'] = _bh_fdr(sub['低头动_p'].to_numpy(float))
            # Also report family excluding secondary OscRho mean (6 tests) and primary-only (2 tests: lag1/lag2)
            mask_prim = sub['指标'].isin(['lag1 ΔPLS', 'lag2 ΔPLS']).to_numpy()
            sub['q_perm_primary2'] = np.nan
            if mask_prim.sum() > 0:
                sub.loc[sub.index[mask_prim], 'q_perm_primary2'] = _bh_fdr(
                    sub.loc[sub.index[mask_prim], 'p_perm'].to_numpy(float)
                )
            out_parts.append(sub)
        out_df = pd.concat(out_parts, ignore_index=True)
        out_df.to_csv(tables_dir / 'Q3_常模偏离校准前后对比_含FDR.csv', index=False, encoding='utf-8-sig')
        cal_sub = out_df[out_df['模型'] == 'A-E3-Cal']
        summary['q3_normative_cal'] = cal_sub[
            ['指标', '组差_MDD减HC', '偏相关r', 'p_perm', 'q_perm_7', 'q_perm_primary2', 'TR2s_q_7', '低头动_q_7', 'HC_ICC', 'MDD_ICC']
        ].to_dict(orient='records')

    # 2. 全脑SVR共同因子控制分析.csv: BH-FDR within (模型, 样本口径, 时间指标) 7-network family & (模型, 样本口径) 21-test family
    src_glob = LOCAL_OSC_RESULTS_DIR / 'Q3校准前后复核_A-E3-Cal/表格/全脑SVR共同因子控制分析.csv'
    if src_glob.is_file():
        gdf = pd.read_csv(src_glob)
        gdf = gdf.copy()
        gdf['q_不控_7net'] = np.nan
        gdf['q_控_7net'] = np.nan
        for _, idx in gdf.groupby(['模型', '样本口径', '时间指标']).groups.items():
            gdf.loc[idx, 'q_不控_7net'] = _bh_fdr(gdf.loc[idx, 'p_不控SVR_PC1'].to_numpy(float))
            gdf.loc[idx, 'q_控_7net'] = _bh_fdr(gdf.loc[idx, 'p_控SVR_PC1'].to_numpy(float))
        gdf['q_不控_21'] = np.nan
        gdf['q_控_21'] = np.nan
        for _, idx in gdf.groupby(['模型', '样本口径']).groups.items():
            gdf.loc[idx, 'q_不控_21'] = _bh_fdr(gdf.loc[idx, 'p_不控SVR_PC1'].to_numpy(float))
            gdf.loc[idx, 'q_控_21'] = _bh_fdr(gdf.loc[idx, 'p_控SVR_PC1'].to_numpy(float))
        gdf.to_csv(tables_dir / 'Q3_全脑SVR共同因子控制分析_含FDR.csv', index=False, encoding='utf-8-sig')
        summary['q3_global_svr_rows'] = int(len(gdf))

    # 3. 折内无泄漏 CV 诊断预测
    src_cv = LOCAL_OSC_RESULTS_DIR / 'Q3校准前后复核_A-E3-Cal/表格/折内无泄漏CV诊断预测.csv'
    if src_cv.is_file():
        _copy_if_exists(src_cv, tables_dir / 'Q3_折内无泄漏CV诊断预测.csv')

    return summary


def main():
    tables = OUT_DIR / '表格'
    notes = OUT_DIR / '说明'
    tables.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)

    manifest = {'来源索引': {}}

    # Copy concise Q1-Q3 authoritative summary tables (relative paths recorded, no large intermediate arrays)
    copies = [
        # Q1
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q1.1_静态AR1参数对照.csv', 'Q1_静态AR1参数对照.csv'),
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q1.2_保空间破时间置换.csv', 'Q1_保空间破时间置换.csv'),
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q1.2_纯滞后依赖增益ΔPLS.csv', 'Q1_纯滞后依赖增益ΔPLS.csv'),
        (LOCAL_OSC_RESULTS_DIR / '共享与局域动力学贡献诊断/表格/反事实臂汇总指标.csv', 'Q1_核消融反事实臂汇总.csv'),
        (LOCAL_OSC_RESULTS_DIR / '共享与局域动力学贡献诊断/表格/反事实臂逐lag依赖增益.csv', 'Q1_核消融逐lag增益.csv'),
        (LOCAL_OSC_RESULTS_DIR / '共享与局域动力学贡献诊断/表格/共享与局域Gk分解.csv', 'Q1_共享与局域Gk分解.csv'),
        (LOCAL_OSC_RESULTS_DIR / '共享与局域动力学贡献诊断/表格/反事实配对检验_相对full.csv', 'Q1_核消融配对检验_相对full.csv'),
        (LOCAL_OSC_RESULTS_DIR / '共享与局域动力学贡献诊断/表格/H1低秩与局域方差校准分解_分时距.csv', 'Q1_H1方差校准分解_分时距.csv'),
        (LOCAL_OSC_RESULTS_DIR / 'A-E3-Cal_固定训练参考校准/表格/固定训练参考验证集评估.csv', 'Q1_共享阻尼校准验证集评估.csv'),
        (LOCAL_OSC_RESULTS_DIR / 'A-E3-Cal_固定训练参考校准/表格/固定训练参考逐lag增益.csv', 'Q1_共享阻尼校准逐lag增益.csv'),
        # Q2
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q2.1_双层个体指纹.csv', 'Q2_双层个体指纹.csv'),
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q2.1_群体均值替换反事实.csv', 'Q2_群体均值替换反事实.csv'),
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q2.2_时间尺度层级.csv', 'Q2_时间尺度层级.csv'),
        # Q3 archived references
        (LOCAL_OSC_RESULTS_DIR / 'Q3网络与时间动力学联合分析/表格/协变量控制后独立贡献_回归分解.csv', 'Q3_协变量控制回归分解_A-E3.csv'),
        (LOCAL_OSC_RESULTS_DIR / 'Q3网络与时间动力学联合分析/表格/站点与敏感性分析.csv', 'Q3_站点与LOSO敏感性_A-E3.csv'),
        (LOCAL_OSC_RESULTS_DIR / '机制与可解释性分析/表格/Q3.1_常模负控校准汇总.csv', 'Q3_常模负控校准汇总_A-E3.csv'),
    ]
    for src, dst_name in copies:
        ok = _copy_if_exists(src, tables / dst_name)
        manifest['来源索引'][dst_name] = {'source': str(src.relative_to(ROOT)), 'copied': ok}

    # Check actual filenames inside 共享与局域动力学贡献诊断/表格/ in case names differ
    diag_dir = LOCAL_OSC_RESULTS_DIR / '共享与局域动力学贡献诊断/表格'
    if diag_dir.is_dir():
        manifest['共享与局域诊断可用表'] = sorted(p.name for p in diag_dir.glob('*.csv'))

    fdr_summary = augment_q3_fdr(tables)
    manifest['Q3_FDR补齐摘要'] = fdr_summary

    (notes / 'Q1-Q3证据索引与FDR补齐.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(f'Q1-Q3 evidence consolidation complete -> {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
