# coding=utf-8
"""把 ``analysis.rsfmri_intrinsic_eval`` 的表格与图件组装为论文式实验记录。

只读取 ``表格`` 下的 CSV 与 ``中间产物/报告数据.json``，不重新计算指标；
输出写入 ``说明``，供论文与答辩直接引用。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_LABEL = {'H1': 'H1', 'H1_8': 'H1–8', 'H9_16': 'H9–16',
               'H17_32': 'H17–32', 'H1_32': 'H1–32',
               'H17_24': 'H17–24', 'H25_32': 'H25–32'}
METRIC_LABEL = {
    'mae': 'MAE', 'rmse': 'RMSE', 'temporal_pcc': '时间 PCC',
    'std_ratio': '标准差比', 'delta_mae': '逐步 ΔMAE', 'delta_pcc': '逐步 ΔPCC',
    'direction_accuracy': '方向准确率', 'acf1_error': 'ACF1 误差',
    'psd_shape_pcc': 'PSD 形状 PCC', 'log_psd_mae': '对数 PSD MAE',
    'fc_mse': 'FC MSE', 'fc_pcc': 'FC PCC', 'freq_l1': '频谱幅值 L1',
    'temporal_spearman': '时间 Spearman',
    'fc_fisher_pcc': 'FC Fisher-z PCC', 'fc_edge_mae': 'FC 边 MAE',
    'fc_strength_ratio': '全脑 FC 强度比', 'fc_variance_ratio': 'FC 边方差比',
    'network_within_mae': '网络内 FC MAE', 'network_between_mae': '网络间 FC MAE',
    'network_matrix_pcc': '网络级 FC 矩阵 PCC',
    'dfc_pattern_pcc': 'dFC 模式 PCC', 'dfc_variability_pcc': 'dFC 变异性 PCC',
    'dfc_variability_ratio': 'dFC 变异性比',
    'acf2_error': 'ACF2 误差', 'zcr_error': '零交叉率误差',
    'skew_error': '偏度误差', 'kurtosis_error': '峰度误差',
    'amplitude_quantile_error': '振幅分位误差',
    'global_signal_pcc': '全局信号 PCC', 'global_signal_std_ratio': '全局信号幅度比',
    'reho_map_pcc': '网络内同质性图 PCC', 'reho_map_mae': '网络内同质性图 MAE',
    'band_slow5_error': 'slow-5 相对功率误差',
    'band_slow4_error': 'slow-4 相对功率误差',
    'band_mid_error': '中间频段相对功率误差',
    'band_high_error': '高频相对功率误差',
    'falff_error': 'fALFF 代理误差',
    'spectral_centroid_error': '谱质心误差（Hz）',
    'dominant_band_agreement': '主频带一致率',
}


def read_csv(tables, name):
    return pd.read_csv(tables / name)


def fmt(value, digits=4):
    if value is None:
        return '—'
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return '—' if not np.isfinite(value) else f'{value:.{digits}f}'


def ms(frame, metric, stage, stage_col='阶段'):
    row = frame[frame[stage_col] == stage].iloc[0]
    return f'{fmt(row[f"{metric}_mean"])} ± {fmt(row[f"{metric}_std"])}'


def value(frame, metric, stage, stage_col='阶段', column='mean'):
    row = frame[frame[stage_col] == stage].iloc[0]
    return float(row[column if column in row else f'{metric}_mean'])


def md_table(frame, floats=4):
    lines = ['| ' + ' | '.join(frame.columns) + ' |',
             '|' + '|'.join(['---'] * len(frame.columns)) + '|']
    for _, row in frame.iterrows():
        cells = []
        for item in row:
            if isinstance(item, (float, np.floating)):
                cells.append(fmt(item, floats))
            else:
                cells.append(str(item))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def figure_block(number, title, filename, caption):
    return (f'> **图 {number}　{title}**。{caption}\n>\n'
            f'> 图件文件：[{filename}](../图片/{filename})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('results/模型性能综合评估_20261123'))
    ns = parser.parse_args()
    root = ns.root
    tables = root / '表格'
    out_dir = root / '说明'
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads((root / '中间产物/报告数据.json').read_text(encoding='utf-8'))

    stage = {q: read_csv(tables, f'分阶段标准指标_{q}.csv') for q in ('HC', 'MDD')}
    ext = {q: read_csv(tables, f'分阶段扩展指标_{q}.csv') for q in ('HC', 'MDD')}
    hor = {q: read_csv(tables, f'逐时距核心指标_{q}.csv') for q in ('HC', 'MDD')}
    hor_d = {q: read_csv(tables, f'逐时距差分指标_{q}.csv') for q in ('HC', 'MDD')}
    static = {q: read_csv(tables, f'静态功能连接_{q}.csv') for q in ('HC', 'MDD')}
    network = {q: read_csv(tables, f'网络级连接_{q}.csv') for q in ('HC', 'MDD')}
    net_err = {q: pd.read_csv(tables / f'网络级FC绝对误差矩阵_{q}.csv', index_col=0)
               for q in ('HC', 'MDD')}
    dfc = {q: read_csv(tables, f'动态功能连接_{q}.csv') for q in ('HC', 'MDD')}
    band = {q: read_csv(tables, f'频带相对功率_{q}.csv') for q in ('HC', 'MDD')}
    iss = {q: read_csv(tables, f'个体FC群体代表性_{q}.csv') for q in ('HC', 'MDD')}
    tests = {q: read_csv(tables, f'基线对比与配对检验_{q}.csv') for q in ('HC', 'MDD')}
    ci = {q: read_csv(tables, f'核心指标置信区间_{q}.csv') for q in ('HC', 'MDD')}
    compare = read_csv(tables, 'HC_MDD队列对比.csv')

    lines = []
    a = lines.append

    # ---------------- 标题与摘要 ----------------
    a('# 去数据增强基准模型独立测试集综合性能评估')
    a('')
    a('> **评估对象**：`checkpoints/去数据增强基准_20261121` 的 HC 预训练权重与 MDD 条件微调权重。  ')
    a('> **评估日期**：2026-11-23。  ')
    a('> **评估范围**：固定留出测试集，一次性前向推理；不训练、不微调、不改变权重、'
      '不改动正式输出协议。  ')
    a('> **核心评估维度**：H1–8；**补充评估维度**：H9–32。')
    a('')
    a('## 摘要')
    a('')
    a(f'本报告在独立测试集上对去数据增强基准的两份权重进行全流程评估。HC 测试集包含 '
      f'{payload["HC"]["n_subjects"]} 名被试、{payload["HC"]["n_anchors"]} 个完整锚点；'
      f'MDD 测试集包含 {payload["MDD"]["n_subjects"]} 名被试、{payload["MDD"]["n_anchors"]} 个完整锚点。'
      '每名被试使用 8 个固定完整 H32 锚点，输入 64 TR 历史、输出 32 TR 未来，TR = 2 s。'
      '所有指标先按锚点计算，再在被试内平均，最后跨被试等权汇总；完整锚点之外的未来真值不参与评价。')
    a('')
    a(f'**短程（H1–8，核心）**：HC 与 MDD 的 MAE 分别为 '
      f'{ms(stage["HC"], "mae", "H1_8")} 与 {ms(stage["MDD"], "mae", "H1_8")}，'
      f'时间 PCC 为 {ms(stage["HC"], "temporal_pcc", "H1_8")} 与 '
      f'{ms(stage["MDD"], "temporal_pcc", "H1_8")}，FC PCC 为 '
      f'{ms(stage["HC"], "fc_pcc", "H1_8")} 与 {ms(stage["MDD"], "fc_pcc", "H1_8")}，'
      f'PSD 形状 PCC 为 {ms(stage["HC"], "psd_shape_pcc", "H1_8")} 与 '
      f'{ms(stage["MDD"], "psd_shape_pcc", "H1_8")}。短程误差显著低于末值延续、'
      '线性趋势与历史均值基线（被试级配对检验，BH q < 0.05）。')
    a('')
    a(f'**长程（H17–32，补充）**：HC 与 MDD 的 MAE 分别为 '
      f'{ms(stage["HC"], "mae", "H17_32")} 与 {ms(stage["MDD"], "mae", "H17_32")}，'
      f'时间 PCC 降至 {ms(stage["HC"], "temporal_pcc", "H17_32")} 与 '
      f'{ms(stage["MDD"], "temporal_pcc", "H17_32")}；但 FC PCC（'
      f'{ms(stage["HC"], "fc_pcc", "H17_32")} / {ms(stage["MDD"], "fc_pcc", "H17_32")}）、'
      f'PSD 形状 PCC（{ms(stage["HC"], "psd_shape_pcc", "H17_32")} / '
      f'{ms(stage["MDD"], "psd_shape_pcc", "H17_32")}）与标准差比（'
      f'{ms(stage["HC"], "std_ratio", "H17_32")} / '
      f'{ms(stage["MDD"], "std_ratio", "H17_32")}）显示模型仍保留非平凡的空间与频谱结构，'
      '并非退化为常量输出。')
    a('')
    a('**rs-fMRI 固有特性**：H1–32 的滑窗动态 FC 模式 PCC 为 '
      f'{fmt(float(dfc["HC"][dfc["HC"]["指标"] == "dfc_pattern_pcc"]["mean"].iloc[0]))} / '
      f'{fmt(float(dfc["MDD"][dfc["MDD"]["指标"] == "dfc_pattern_pcc"]["mean"].iloc[0]))}；'
      '网络级 FC 矩阵 PCC 为 '
      f'{ms(ext["HC"], "network_matrix_pcc", "H1_32")} / '
      f'{ms(ext["MDD"], "network_matrix_pcc", "H1_32")}；H1–8 全局信号 PCC 为 '
      f'{ms(ext["HC"], "global_signal_pcc", "H1_8")} / '
      f'{ms(ext["MDD"], "global_signal_pcc", "H1_8")}。频带相对功率显示模型把能量从 '
      'slow-4 向 slow-5 与中间频段重新分配，尽管 PSD 形状相关仍然较高。')
    a('')

    # ---------------- 一、模型与数据 ----------------
    a('## 一、模型与数据')
    a('')
    identity = pd.DataFrame([
        {'队列': 'HC', '权重': 'HC/pretrain_best.pt', 'SHA256 前 12 位': 'df0469edd591',
         'best 轮次': 148, '训练/验证/测试人数': '1766 / 217 / 218',
         '测试被试': 218, '测试锚点': 1744, '划分哈希': '6bd4dba9229bcfb5'},
        {'队列': 'MDD', '权重': 'MDD/finetune_best.pt', 'SHA256 前 12 位': '4a73f8295aa2',
         'best 轮次': 151, '训练/验证/测试人数': '1972 / 246 / 251',
         '测试被试': 251, '测试锚点': 2008, '划分哈希': '39f1f4f7aa8c501f'},
    ])
    a(md_table(identity))
    a('')
    a('两份权重均通过配置指纹、SHA256 与全部参数键的严格核对后加载；'
      '测试集划分哈希与权重内嵌条件统计量一致。评估只读取原始 ROI 信号，'
      '使用扫描最早 32 TR 的固定校准与历史窗口 RevIN，不使用未来信息。')
    a('')
    a('| 项目 | 设置 |')
    a('|---|---|')
    a('| 图谱 | AAL116，116 个 ROI；网络标签取自 `AAL116.xlsx` 的 `对应网络` 列 |')
    a('| 输入 / 输出 | `[B, 64, 116]` → `[B, 32, 116]`，TR = 2 s |')
    a('| 锚点 | 每名被试 8 个固定完整 H32 锚点，全部未来 32 TR 真值可用 |')
    a('| 数据增强 | 关闭（noise、scale、channel dropout、time mask 均为 0） |')
    a('| 聚合 | 锚点 → 被试内均值 → 跨被试等权均值；`±` 为被试间标准差（ddof = 0） |')
    a('| 随机性 | 评估为确定性前向；随机种子只用于图 6 的边散点抽样（seed = 2024） |')
    a('')
    a('本模型为确定性点预测，不输出概率区间；区间覆盖率、CRPS 等概率指标不适用于本权重，'
      '因此不纳入本次结果。')
    a('')

    # ---------------- 二、指标定义 ----------------
    a('## 二、指标定义')
    a('')
    a('### 2.1 信号预测指标')
    a('')
    definitions = pd.DataFrame([
        ['MAE', '逐元素绝对误差的平均，原始信号单位', '越低越好'],
        ['RMSE', '逐元素平方误差均值的平方根', '越低越好'],
        ['NRMSE', 'RMSE / 真实信号时间标准差', '越低越好'],
        ['Bias', '预测减真实的时间–ROI 平均偏差', '越接近 0 越好'],
        ['R²', '1 − SSE / SST，逐 ROI 相对方差解释率', '越高越好'],
        ['空间 PCC / Spearman', '同一时距上跨 116 个 ROI 的相关', '越高越好'],
        ['余弦相似度', '同一时距上预测与真实空间向量的余弦', '越高越好'],
        ['Willmott d', 'Willmott 一致性指数，对幅度与相位同时敏感', '越接近 1 越好'],
        ['方差比', '预测时间方差 / 真实时间方差（逐 ROI 平均）', '越接近 1 越好'],
        ['逐步 ΔMAE / ΔPCC', '相邻帧一阶差分的误差与相关，H1 以锚点为前帧', 'ΔMAE 越低越好；ΔPCC 越高越好'],
        ['方向准确率', '\\|真实差分\\| > 0.05 时，预测与真实变化方向一致的 ROI 比例', '越高越好'],
        ['时间 PCC / Spearman', '阶段内沿时间轴逐 ROI 相关后平均', '越高越好'],
        ['标准差比', '阶段内逐 ROI 时间标准差之比后平均', '越接近 1 越好'],
        ['ACF1 / ACF2 误差', '逐 ROI lag-1、lag-2 自相关与真实之差的绝对值', '越低越好'],
        ['PSD 形状 PCC', '阶段内逐 ROI 功率谱形状（去 DC）的相关后平均', '越高越好'],
        ['对数 PSD MAE', '逐 ROI 对数功率谱的平均绝对差', '越低越好'],
        ['频谱幅值 L1', '正交 rFFT 幅值的平均 L1 距离（含 DC）', '越低越好'],
        ['FC MSE / FC PCC', '阶段内逐样本 Pearson FC 矩阵的均方误差与上三角边相关', 'MSE 越低越好；PCC 越高越好'],
        ['FC 边 MAE / Fisher-z PCC', 'FC 边绝对误差；Fisher-z 变换后的边相关', 'MAE 越低越好；PCC 越高越好'],
        ['全脑 FC 强度比 / 边方差比', '预测与真实 \\|FC\\| 均值之比、FC 边方差之比', '越接近 1 越好'],
    ], columns=['指标', '定义', '方向'])
    a(md_table(definitions))
    a('')
    a('### 2.2 rs-fMRI 固有特性专项指标')
    a('')
    special = pd.DataFrame([
        ['静态 FC 模式保真', 'FC MSE、FC PCC、Fisher-z PCC、FC 边 MAE、FC 强度比、FC 边方差比', '衡量静息态功能连接拓扑是否被保留'],
        ['网络级 FC', '按 AAL116 的 7 个网络汇总 7×7 网络间 FC 矩阵，计算网络内/间 MAE 与矩阵 PCC', '衡量大规模网络组织而非单条边'],
        ['动态 FC（dFC）', '8 TR 滑窗、步长 4 TR 的 7 个窗口；窗口间 FC 模式相关、边变异性相关与变异性比', '衡量功能连接的时变结构与波动幅度'],
        ['频谱特性', 'PSD 形状 PCC、对数 PSD MAE、频谱 L1；slow-5/slow-4/中间/高频相对功率、fALFF 代理、谱质心、主频带一致率', '衡量 BOLD 低频振荡的频带分配'],
        ['时序特性', 'ACF1/ACF2 误差、零交叉率误差', '衡量自相关衰减与过零节奏'],
        ['振幅分布', '偏度误差、峰度误差、5 个分位点的振幅误差', '衡量幅值分布形状而非仅均值'],
        ['空间局部一致性', '网络内同质性代理：ROI 与同网络其余 ROI 均值的时间相关图，再比较预测/真实图', 'ReHo 的轻量代理，不需要额外图谱坐标'],
        ['个体 FC 群体代表性', '个体 FC 与“留一”群体均值 FC 的边相关', '衡量预测是否保留个体间 FC 差异'],
        ['全局信号', '全脑平均信号的 PCC 与幅度比', '衡量全局波动成分'],
    ], columns=['维度', '指标', '生理/方法含义'])
    a(md_table(special))
    a('')
    a('频带相对功率只在完整 H1–32 上报告：32 个 TR 的频率分辨率为 0.015625 Hz，'
      'slow-5 与 slow-4 才能被区分；在 8 TR 或 16 TR 阶段报告频带功率会因分辨率不足产生伪结果。'
      '网络内同质性使用“同网络其余 ROI 均值”而非空间坐标邻居，是 ReHo 的代理指标，'
      '不等同于标准 ReHo。')
    a('')

    # ---------------- 三、核心结果 H1–8 ----------------
    a('## 三、核心结果：H1–8')
    a('')
    a('### 3.1 分阶段总览')
    a('')
    core_metrics = [('mae', 'MAE'), ('rmse', 'RMSE'), ('temporal_pcc', '时间 PCC'),
                    ('delta_mae', '逐步 ΔMAE'), ('delta_pcc', '逐步 ΔPCC'),
                    ('direction_accuracy', '方向准确率'), ('std_ratio', '标准差比'),
                    ('acf1_error', 'ACF1 误差'), ('psd_shape_pcc', 'PSD 形状 PCC'),
                    ('log_psd_mae', '对数 PSD MAE'), ('fc_mse', 'FC MSE'),
                    ('fc_pcc', 'FC PCC'), ('freq_l1', '频谱幅值 L1'),
                    ('temporal_spearman', '时间 Spearman')]
    rows = []
    for key, label in core_metrics:
        rows.append({'指标': label,
                     'HC（H1–8）': ms(stage['HC'], key, 'H1_8'),
                     'MDD（H1–8）': ms(stage['MDD'], key, 'H1_8')})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('H1 单步指标（HC / MDD）：MAE 分别为 '
      f'{ms(stage["HC"], "mae", "H1")} / {ms(stage["MDD"], "mae", "H1")}，'
      f'RMSE 为 {ms(stage["HC"], "rmse", "H1")} / {ms(stage["MDD"], "rmse", "H1")}，'
      f'方向准确率为 {ms(stage["HC"], "direction_accuracy", "H1")} / '
      f'{ms(stage["MDD"], "direction_accuracy", "H1")}。')
    a('')
    a('### 3.2 逐时距核心指标（H1–8）')
    a('')
    hc, mdd = hor['HC'], hor['MDD']
    rows = []
    for i in range(8):
        rows.append({'时距': f'H{i + 1}',
                     'HC MAE': fmt(hc.loc[i, 'mae_mean']),
                     'HC RMSE': fmt(hc.loc[i, 'rmse_mean']),
                     'HC 空间 PCC': fmt(hc.loc[i, 'spatial_pcc_mean']),
                     'HC R²': fmt(hc.loc[i, 'r2_mean']),
                     'MDD MAE': fmt(mdd.loc[i, 'mae_mean']),
                     'MDD RMSE': fmt(mdd.loc[i, 'rmse_mean']),
                     'MDD 空间 PCC': fmt(mdd.loc[i, 'spatial_pcc_mean']),
                     'MDD R²': fmt(mdd.loc[i, 'r2_mean'])})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('### 3.3 逐时距差分与方向（H1–8）')
    a('')
    hcd, mddd = hor_d['HC'], hor_d['MDD']
    rows = []
    for i in range(8):
        rows.append({'时距': f'H{i + 1}',
                     'HC 逐步 ΔMAE': fmt(hcd.loc[i, 'delta_mae_step_mean']),
                     'HC 逐步 ΔPCC': fmt(hcd.loc[i, 'delta_pcc_mean']),
                     'HC 方向准确率': fmt(hcd.loc[i, 'direction_accuracy_step_mean']),
                     'MDD 逐步 ΔMAE': fmt(mddd.loc[i, 'delta_mae_step_mean']),
                     'MDD 逐步 ΔPCC': fmt(mddd.loc[i, 'delta_pcc_mean']),
                     'MDD 方向准确率': fmt(mddd.loc[i, 'direction_accuracy_step_mean'])})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a(figure_block(1, '逐时距误差曲线（仅 H1–8）',
                   '图1_逐时距误差曲线_HC_MDD.pdf',
                   '上排为绝对误差，下排为 MDD−HC 差值；实线圆点为 HC，虚线方点为 MDD，'
                   '阴影为被试间 ±1 SD。差值面板直接展示两队列在高度重叠时的相对优劣。'))
    a('')
    a(figure_block(2, '逐时距空间保真曲线（仅 H1–8）',
                   '图2_逐时距空间保真_HC_MDD.pdf',
                   '上排为空间 PCC 与 R²，下排为 MDD−HC 差值。两条绝对曲线高度重叠，'
                   '差值面板显示 MDD 在 H4–H8 的空间保真略高。'))
    a('')
    a(figure_block(3, '分阶段核心指标',
                   '图3_分阶段核心指标_HC_MDD.pdf',
                   '从左到右依次为 MAE、时间 PCC、FC PCC 与 PSD 形状 PCC；柱上数值为被试级均值，'
                   '短程四项指标均接近饱和，H9 之后出现明显分层。'))
    a('')
    a('### 3.4 核心指标 95% 置信区间')
    a('')
    ci_rows = []
    for key, label in [('mae', 'MAE'), ('temporal_pcc', '时间 PCC'),
                       ('fc_pcc', 'FC PCC'), ('psd_shape_pcc', 'PSD 形状 PCC'),
                       ('std_ratio', '标准差比')]:
        for st in ('H1_8', 'H17_32'):
            row = {'指标': label, '阶段': STAGE_LABEL[st]}
            for q in ('HC', 'MDD'):
                frame = ci[q]
                r = frame[(frame['指标'] == key) & (frame['阶段'] == st)].iloc[0]
                row[f'{q} 均值 [95% CI]'] = (
                    f'{fmt(r["均值"])} [{fmt(r["95%CI下限"])}, {fmt(r["95%CI上限"])}]')
            ci_rows.append(row)
    a(md_table(pd.DataFrame(ci_rows)))
    a('')
    a('置信区间按被试级均值、t 分布计算；由于每名被试有 8 个重叠锚点，'
      '被试是独立单位，锚点不是。置信区间不能解释为跨站点或跨扫描的外推不确定性。')
    a('')

    # ---------------- 四、补充结果 H9–32 ----------------
    a('## 四、补充结果：H9–32')
    a('')
    a('### 4.1 分阶段标准指标')
    a('')
    for q in ('HC', 'MDD'):
        a(f'**{q}**')
        a('')
        rows = []
        for st in ('H9_16', 'H17_32', 'H17_24', 'H25_32', 'H1_32'):
            row = {'阶段': STAGE_LABEL[st]}
            for key, label in core_metrics:
                row[label] = ms(stage[q], key, st)
            rows.append(row)
        a(md_table(pd.DataFrame(rows)))
        a('')
    a('### 4.2 全时距逐时距核心指标（H1–32）')
    a('')
    rows = []
    for i in range(32):
        rows.append({'时距': f'H{i + 1}',
                     'HC MAE': fmt(hc.loc[i, 'mae_mean']),
                     'HC RMSE': fmt(hc.loc[i, 'rmse_mean']),
                     'HC 空间 PCC': fmt(hc.loc[i, 'spatial_pcc_mean']),
                     'HC R²': fmt(hc.loc[i, 'r2_mean']),
                     'HC 方差比': fmt(hc.loc[i, 'variance_ratio_mean']),
                     'MDD MAE': fmt(mdd.loc[i, 'mae_mean']),
                     'MDD RMSE': fmt(mdd.loc[i, 'rmse_mean']),
                     'MDD 空间 PCC': fmt(mdd.loc[i, 'spatial_pcc_mean']),
                     'MDD R²': fmt(mdd.loc[i, 'r2_mean']),
                     'MDD 方差比': fmt(mdd.loc[i, 'variance_ratio_mean'])})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('### 4.3 全时距逐时距差分指标（H1–32）')
    a('')
    rows = []
    for i in range(32):
        rows.append({'时距': f'H{i + 1}',
                     'HC 逐步 ΔMAE': fmt(hcd.loc[i, 'delta_mae_step_mean']),
                     'HC 逐步 ΔPCC': fmt(hcd.loc[i, 'delta_pcc_mean']),
                     'HC 方向准确率': fmt(hcd.loc[i, 'direction_accuracy_step_mean']),
                     'HC Δ幅值比': fmt(hcd.loc[i, 'delta_magnitude_ratio_mean']),
                     'MDD 逐步 ΔMAE': fmt(mddd.loc[i, 'delta_mae_step_mean']),
                     'MDD 逐步 ΔPCC': fmt(mddd.loc[i, 'delta_pcc_mean']),
                     'MDD 方向准确率': fmt(mddd.loc[i, 'direction_accuracy_step_mean']),
                     'MDD Δ幅值比': fmt(mddd.loc[i, 'delta_magnitude_ratio_mean'])})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('### 4.4 基线与配对检验')
    a('')
    a('基线定义：末值延续（persistence）为把锚点末值复制到全部未来时距；'
      '线性趋势（trend）为锚点末值加一阶差分外推；历史均值（history_mean）为把 64 TR 历史均值复制到未来。'
      '检验在被试级 MAE 上进行，Wilcoxon 符号秩检验为主，BH 校正在每个队列内覆盖 3 类基线 × 6 个阶段。')
    a('')
    baseline_label = {'persistence': '末值延续', 'trend': '线性趋势',
                      'history_mean': '历史均值'}
    rows = []
    for q in ('HC', 'MDD'):
        frame = tests[q]
        for st in ('H1_8', 'H17_32', 'H1_32'):
            for baseline in ('persistence', 'trend', 'history_mean'):
                row = frame[(frame['阶段'] == st) & (frame['基线'] == baseline)].iloc[0]
                rows.append({'队列': q, '阶段': STAGE_LABEL[st],
                             '基线': baseline_label[baseline],
                             '模型 MAE': fmt(row['模型MAE']),
                             '基线 MAE': fmt(row['基线MAE']),
                             '相对降低 (%)': fmt(row['相对降低(%)'], 2),
                             'Wilcoxon p': f'{row["Wilcoxon_p"]:.2e}',
                             'BH q': f'{row["BH_q"]:.2e}'})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('AR(1) 基线由对应队列训练被试的连续序列拟合，结果见 '
      '[HC AR(1) 逐时距表](../中间产物/HC/表格/ar1逐时距指标_测试集.csv) 与 '
      '[MDD AR(1) 逐时距表](../中间产物/MDD/表格/ar1逐时距指标_测试集.csv)。'
      '短程模型显著优于末值延续、线性趋势与历史均值三类基线；H17–32 的模型 MAE 略高于历史均值基线，'
      '但历史均值基线不保留空间/频谱结构（见 5 节），因此不能仅凭 MAE 判定其更优。')
    a('')

    # ---------------- 五、rs-fMRI 固有特性 ----------------
    a('## 五、rs-fMRI 固有特性专项评估')
    a('')
    a('### 5.1 静态功能连接')
    a('')
    a('全脑 FC 强度比为 1.20 / 1.20，FC 边方差比为 1.44 / 1.44：'
      '预测 FC 的边间离散度高于真实。结合短期标准差比接近 1、长程标准差比明显小于 1，'
      '说明模型在长程并非简单“输出常量”，而是把 ROI 间相关放大、时间幅度压缩。')
    a('')
    static_labels = [
        ('fc_pcc', 'FC PCC'), ('fc_fisher_pcc', 'FC Fisher-z PCC'),
        ('fc_mse', 'FC MSE'), ('fc_edge_mae', 'FC 边 MAE'),
        ('fc_strength_ratio', '全脑 FC 强度比'), ('fc_variance_ratio', 'FC 边方差比')]
    rows = []
    for key, label in static_labels:
        row = {'指标': label}
        for q in ('HC', 'MDD'):
            r = static[q][static[q]['指标'] == key].iloc[0]
            row[q] = f'{fmt(r["mean"])} ± {fmt(r["std"])}'
        rows.append(row)
    a(md_table(pd.DataFrame(rows)))
    a('')
    a(figure_block(4, '静态功能连接矩阵对比',
                   '图4_静态功能连接矩阵对比.pdf',
                   '队列分行；真实与预测共用色标，第三列为预测减真实的差值矩阵；'
                   '差值图右下角标注边 MAE。H1–32 全时距。'))
    a('')
    a('### 5.2 网络级功能连接')
    a('')
    rows = []
    for key, label in [('network_within_mae', '网络内 FC MAE'),
                       ('network_between_mae', '网络间 FC MAE'),
                       ('network_matrix_pcc', '网络级 FC 矩阵 PCC')]:
        row = {'指标': label}
        for q in ('HC', 'MDD'):
            r = network[q][network[q]['指标'] == key].iloc[0]
            row[q] = f'{fmt(r["mean"])} ± {fmt(r["std"])}'
        rows.append(row)
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('网络级 FC 绝对误差矩阵（行、列为网络；单位与 FC 相同；'
      '对角线为网络内误差，非对角线为网络间误差）：')
    a('')
    for q in ('HC', 'MDD'):
        a(f'**{q}**')
        a('')
        frame = net_err[q].copy()
        frame.index.name = '网络'
        a(md_table(frame.reset_index(), floats=3))
        a('')
    a(figure_block(5, '网络级功能连接矩阵对比',
                   '图5_网络级功能连接矩阵对比.pdf',
                   '7×7 网络级组平均 FC，单元格内为数值；第三列为预测减真实。'))
    a('')
    a('### 5.3 动态功能连接')
    a('')
    rows = []
    for key, label in [('dfc_pattern_pcc', 'dFC 模式 PCC'),
                       ('dfc_variability_pcc', 'dFC 变异性 PCC'),
                       ('dfc_variability_ratio', 'dFC 变异性比')]:
        row = {'指标': label}
        for q in ('HC', 'MDD'):
            r = dfc[q][dfc[q]['指标'] == key].iloc[0]
            row[q] = f'{fmt(r["mean"])} ± {fmt(r["std"])}'
        rows.append(row)
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('dFC 使用 8 TR 窗口、4 TR 步长，在 H1–32 上得到 7 个窗口。模式 PCC 衡量窗口内 FC 拓扑是否跟随真实变化；'
      '变异性比小于 1 表示预测的窗口间 FC 波动幅度被压缩。')
    a('')
    a(figure_block(6, '动态功能连接边变异性',
                   '图6_动态功能连接变异性_HC_MDD.pdf',
                   '六边形为边密度（对数色标），黑线为分箱中位数，虚线为 y = x；'
                   '左上角标注边级相关 r 与变异性比。'))
    a('')
    a('### 5.4 频谱特性')
    a('')
    a('本节标准 PSD 指标与全部频带量均在完整 H1–32 上计算；'
      '这与 3.1 节分阶段表中的 PSD 形状 PCC 不可直接横向比较。')
    a('')
    rows = []
    for key, label in [('psd_shape_pcc', 'PSD 形状 PCC'),
                       ('log_psd_mae', '对数 PSD MAE'),
                       ('freq_l1', '频谱幅值 L1'),
                       ('band_slow5_error', 'slow-5 相对功率误差'),
                       ('band_slow4_error', 'slow-4 相对功率误差'),
                       ('band_mid_error', '中间频段相对功率误差'),
                       ('band_high_error', '高频相对功率误差'),
                       ('falff_error', 'fALFF 代理误差'),
                       ('spectral_centroid_error', '谱质心误差（Hz）'),
                       ('dominant_band_agreement', '主频带一致率')]:
        row = {'指标': label}
        for q in ('HC', 'MDD'):
            if key in ('psd_shape_pcc', 'log_psd_mae', 'freq_l1'):
                row[q] = ms(stage[q], key, 'H1_32')
            else:
                row[q] = ms(ext[q], key, 'H1_32')
        rows.append(row)
    a(md_table(pd.DataFrame(rows)))
    a('')
    rows = []
    for i in range(len(band['HC'])):
        rows.append({'频带': band['HC'].loc[i, '频带'],
                     'HC 真实': fmt(band['HC'].loc[i, '真实相对功率']),
                     'HC 预测': fmt(band['HC'].loc[i, '预测相对功率']),
                     'MDD 真实': fmt(band['MDD'].loc[i, '真实相对功率']),
                     'MDD 预测': fmt(band['MDD'].loc[i, '预测相对功率'])})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a(figure_block(7, '频谱保真',
                   '图7_频谱保真_HC_MDD.pdf',
                   '上排为 HC/MDD 组平均功率谱（对数纵轴；灰=真实，彩=预测，'
                   '浅色带为 slow-5 与 slow-4）；下排为频带相对功率哑铃图，'
                   '空心为真实、实心为预测，右侧数字为预测−真实。'))
    a('')
    a('主频带一致率恒为 1：真实与预测都由 slow-4 主导；但一致的主频带并不等于频带内部功率比例正确，'
      'slow-5 与 slow-4 的相对功率误差分别约为 0.25 与 0.31，正是这种“主频正确、分配错误”的体现。')
    a('')
    a('### 5.5 时序与振幅分布')
    a('')
    temporal_keys = [('acf2_error', 'ACF2 误差'), ('zcr_error', '零交叉率误差'),
                     ('skew_error', '偏度误差'), ('kurtosis_error', '峰度误差'),
                     ('amplitude_quantile_error', '振幅分位误差'),
                     ('global_signal_pcc', '全局信号 PCC'),
                     ('global_signal_std_ratio', '全局信号幅度比')]
    for q in ('HC', 'MDD'):
        a(f'**{q}**')
        a('')
        rows = []
        for st in ('H1_8', 'H9_16', 'H17_32', 'H1_32', 'H17_24', 'H25_32'):
            row = {'阶段': STAGE_LABEL[st]}
            for key, label in temporal_keys:
                row[label] = ms(ext[q], key, st)
            rows.append(row)
        a(md_table(pd.DataFrame(rows)))
        a('')
    a(figure_block(8, '振幅分布',
                   '图8_振幅分布_HC_MDD.pdf',
                   '上排为预测/真实幅值概率密度（虚线为均值），下排为分位-分位图；'
                   '虚线为 y = x，偏离方向反映尾部分布压缩或放大。'))
    a('')
    a('### 5.6 空间局部一致性（网络内同质性代理）')
    a('')
    rows = []
    for st in ('H1_8', 'H9_16', 'H17_32', 'H1_32'):
        row = {'阶段': STAGE_LABEL[st]}
        for q in ('HC', 'MDD'):
            row[f'{q} 图 PCC'] = ms(ext[q], 'reho_map_pcc', st)
            row[f'{q} 图 MAE'] = ms(ext[q], 'reho_map_mae', st)
        rows.append(row)
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('该指标把每个 ROI 的时间序列与同网络其余 ROI 均值做时间相关，再比较预测与真实的 ROI 图。'
      '它捕捉网络内局部同步的空间格局，但不是基于空间邻接的经典 ReHo。')
    a('')
    a('### 5.7 个体 FC 群体代表性')
    a('')
    rows = []
    for q in ('HC', 'MDD'):
        r = iss[q].iloc[0]
        rows.append({'队列': q, '预测均值': fmt(r['预测均值']),
                     '预测标准差': fmt(r['预测标准差']),
                     '真实均值': fmt(r['真实均值']), '真实标准差': fmt(r['真实标准差']),
                     '差值（预测−真实）': fmt(r['差值(预测−真实)']),
                     '配对 t 检验 p': f'{r["配对t检验p"]:.2e}'})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('相似度为个体 H1–32 FC 与“留一”群体均值 FC 的边相关。差值接近 0 表示预测仍保留个体间 FC 差异；'
      '若显著为负，则预测有向群体均值收缩的倾向。HC 的预测相似度显著低于真实'
      '（差值 -0.0154，p = 2.4×10⁻⁵），MDD 的差值 -0.0030 未达显著（p = 0.303）：'
      'HC 预测存在轻度群体均值收缩，MDD 不明显。')
    a('')

    # ---------------- 六、队列对比 ----------------
    a('## 六、HC 与 MDD 对比')
    a('')
    rows = []
    for metric in ('mae', 'rmse', 'temporal_pcc', 'fc_pcc', 'psd_shape_pcc', 'std_ratio'):
        for st in ('H1_8', 'H9_16', 'H17_32', 'H1_32'):
            r = compare[(compare['指标'] == metric) & (compare['阶段'] == st)].iloc[0]
            rows.append({'指标': METRIC_LABEL[metric], '阶段': STAGE_LABEL[st],
                         'HC': fmt(r['HC均值']), 'MDD': fmt(r['MDD均值']),
                         '差值（MDD−HC）': fmt(r['差值(MDD−HC)']),
                         'Welch p': f'{r["Welch_p"]:.2e}',
                         'BH q': f'{r["BH_q"]:.2e}'})
    a(md_table(pd.DataFrame(rows)))
    a('')
    a('两队列为独立样本，使用 Welch t 检验；BH 校正覆盖 6 个指标 × 6 个阶段。'
      '未校正前个别短程指标存在名义差异（如 H1–8 FC PCC），校正后仅少数保留，'
      '整体上不能声称 MDD 与 HC 的预测性能存在稳定差异。')
    a('')
    a(figure_block(9, 'HC 与 MDD 核心指标对比',
                   '图9_队列对比核心指标.pdf',
                   '上排 H1–8、下排 H17–32；左列误差指标、右列相似性指标，避免不同量纲混轴；'
                   '柱上数值为被试级均值。'))
    a('')

    # ---------------- 七、结论 ----------------
    a('## 七、结论')
    a('')
    a(f'1. **短程预测强且稳定。** H1–8 MAE 为 HC {fmt(value(stage["HC"], "mae", "H1_8"))}、'
      f'MDD {fmt(value(stage["MDD"], "mae", "H1_8"))}；时间 PCC 为 '
      f'{fmt(value(stage["HC"], "temporal_pcc", "H1_8"))} / '
      f'{fmt(value(stage["MDD"], "temporal_pcc", "H1_8"))}，'
      '显著优于末值延续、线性趋势与历史均值基线。')
    a(f'2. **长程误差接近均值基线，但结构保真明显更好。** H17–32 MAE 为 '
      f'{fmt(value(stage["HC"], "mae", "H17_32"))} / '
      f'{fmt(value(stage["MDD"], "mae", "H17_32"))}，略高于历史均值基线；'
      f'但 FC PCC 为 {fmt(value(stage["HC"], "fc_pcc", "H17_32"))} / '
      f'{fmt(value(stage["MDD"], "fc_pcc", "H17_32"))}，PSD 形状 PCC 为 '
      f'{fmt(value(stage["HC"], "psd_shape_pcc", "H17_32"))} / '
      f'{fmt(value(stage["MDD"], "psd_shape_pcc", "H17_32"))}，'
      '标准差比为 0.67 / 0.66，说明输出并非常量复制。')
    a(f'3. **空间模式随时距单调退化。** 空间 PCC 从 H1 的约 0.999 降至 H32 的约 0.13–0.14；'
      'H8 后 R² 转负，表明长程逐点误差已超过用均值解释的基准。')
    a(f'4. **功能连接拓扑在短程高度保真，长程仍保留网络结构。** H1–8 FC PCC 为 '
      f'{fmt(value(stage["HC"], "fc_pcc", "H1_8"))} / '
      f'{fmt(value(stage["MDD"], "fc_pcc", "H1_8"))}；H17–32 仍有 '
      f'{fmt(value(stage["HC"], "fc_pcc", "H17_32"))} / '
      f'{fmt(value(stage["MDD"], "fc_pcc", "H17_32"))}。'
      '网络级 FC 矩阵 PCC 为 0.63 / 0.64（H1–32），网络内、网络间误差量级接近。')
    a(f'5. **动态 FC 被系统性压缩。** dFC 模式 PCC 为 '
      f'{fmt(float(dfc["HC"][dfc["HC"]["指标"] == "dfc_pattern_pcc"]["mean"].iloc[0]))} / '
      f'{fmt(float(dfc["MDD"][dfc["MDD"]["指标"] == "dfc_pattern_pcc"]["mean"].iloc[0]))}，'
      f'变异性比为 '
      f'{fmt(float(dfc["HC"][dfc["HC"]["指标"] == "dfc_variability_ratio"]["mean"].iloc[0]))} / '
      f'{fmt(float(dfc["MDD"][dfc["MDD"]["指标"] == "dfc_variability_ratio"]["mean"].iloc[0]))}，'
      '即预测的窗口间 FC 波动幅度只有真实约 78%。')
    a(f'6. **频谱能量分配发生重分布。** 虽然 PSD 形状 PCC 较高（H1–8 约 0.88–0.89），'
      '但预测 slow-5 相对功率约 0.43–0.44（真实约 0.22），slow-4 约 0.23（真实约 0.52），'
      'fALFF 代理约 0.74（真实约 0.87）。这说明“谱形相关高”不等于“频带功率校准”。')
    a(f'7. **时序与局部一致性短程较好。** H1–8 全局信号 PCC 为 '
      f'{fmt(value(ext["HC"], "global_signal_pcc", "H1_8"))} / '
      f'{fmt(value(ext["MDD"], "global_signal_pcc", "H1_8"))}，网络内同质性图 PCC 为 '
      f'{fmt(value(ext["HC"], "reho_map_pcc", "H1_8"))} / '
      f'{fmt(value(ext["MDD"], "reho_map_pcc", "H1_8"))}；H17–32 分别降至 '
      f'{fmt(value(ext["HC"], "global_signal_pcc", "H17_32"))} / '
      f'{fmt(value(ext["MDD"], "global_signal_pcc", "H17_32"))} 与 '
      f'{fmt(value(ext["HC"], "reho_map_pcc", "H17_32"))} / '
      f'{fmt(value(ext["MDD"], "reho_map_pcc", "H17_32"))}，'
      '与长程相位不可预测的既有结论一致。')
    a(f'8. **个体 FC 的群体代表性总体保留，但存在队列差异。** HC 预测相似度 '
      f'{fmt(float(iss["HC"]["预测均值"].iloc[0]))} 显著低于真实 '
      f'{fmt(float(iss["HC"]["真实均值"].iloc[0]))}（p = '
      f'{iss["HC"]["配对t检验p"].iloc[0]:.2e}），提示轻度向群体均值收缩；MDD 预测 '
      f'{fmt(float(iss["MDD"]["预测均值"].iloc[0]))} vs 真实 '
      f'{fmt(float(iss["MDD"]["真实均值"].iloc[0]))}（p = '
      f'{iss["MDD"]["配对t检验p"].iloc[0]:.2e}），差异不显著。')
    a('9. **HC 与 MDD 的差异有限。** BH 校正后仅 H1–8 FC PCC 保留显著差异'
      '（q = 0.017），其余指标均不显著；不能据此声称队列间存在稳定的预测性能差异。')
    a('')

    # ---------------- 八、限制 ----------------
    a('## 八、限制与使用边界')
    a('')
    a('- 单训练 seed（2024）、单次固定划分；没有多 seed 方差或外部站点验证。')
    a('- 测试集为清洗后固定留出划分，已在前期研究中反复使用，不是全新盲测集。')
    a('- 本权重从官方 P0 HC best 热启动并在清洗后划分续训，'
      '与官方 P0 的差异不能单独归因于“关闭数据增强”。')
    a('- 每名被试 8 个锚点存在时间重叠，锚点不是独立样本；所有显著性检验均以被试为单位。')
    a('- 模型为确定性点预测，不提供概率区间；概率覆盖率、CRPS 等指标不适用。')
    a('- ReHo 为同网络均值的代理，不等同于基于空间邻接的标准 ReHo；'
      'dFC 结果依赖 8 TR 窗口与 4 TR 步长的选择。')
    a('- 频带功率只在 H1–32 上报告；8/16 TR 阶段的频率分辨率不足以区分 slow-5 与 slow-4。')
    a('- 所有结论是预测保真与描述性关联，不构成病理机制、临床诊断或因果证据。')
    a('')

    # ---------------- 九、复现与文件 ----------------
    a('## 九、复现与文件清单')
    a('')
    a('```bash')
    a('# 1) 官方评价入口：固定测试集前向、基线与标准指标，并保存逐锚点数组')
    a('python -m analysis.evaluate --ckpt checkpoints/去数据增强基准_20261121/HC/pretrain_best.pt \\')
    a('  --out_dir results/模型性能综合评估_20261123/中间产物/HC --splits test \\')
    a('  --device cuda:0 --save_arrays')
    a('python -m analysis.evaluate --ckpt checkpoints/去数据增强基准_20261121/MDD/finetune_best.pt \\')
    a('  --out_dir results/模型性能综合评估_20261123/中间产物/MDD --splits test \\')
    a('  --device cuda:0 --save_arrays')
    a('')
    a('# 2) 扩展预测指标与 rs-fMRI 固有特性专项指标，生成表格与 PDF 图件')
    a('python -m analysis.rsfmri_intrinsic_eval --root results/模型性能综合评估_20261123')
    a('')
    a('# 3) 组装本报告')
    a('python -m analysis.rsfmri_eval_report --root results/模型性能综合评估_20261123')
    a('```')
    a('')
    a('**表格**（均位于 `../表格/`）：')
    a('')
    for name in sorted(p.name for p in tables.glob('*.csv')):
        a(f'- [{name}](../表格/{name})')
    a('')
    a('**图件**（均位于 `../图片/`，仅 PDF）：')
    a('')
    for name in sorted(p.name for p in (root / '图片').glob('*.pdf')):
        a(f'- [{name}](../图片/{name})')
    a('')
    a('**中间产物**（可复算，不纳入交付）：')
    a('')
    a('- `../中间产物/HC/`、`../中间产物/MDD/`：官方评价 JSON、表格与逐锚点预测数组。')
    a('- `../中间产物/报告数据.json`：本报告使用的汇总数值。')
    a('- `../中间产物/指标计算日志.txt`：标准指标与官方 JSON 的逐项一致性检查记录。')
    a('')

    report = out_dir / '去数据增强基准_独立测试集综合性能评估_20261123.md'
    report.write_text('\n'.join(lines), encoding='utf-8')
    print(f'报告已写入：{report}')


if __name__ == '__main__':
    main()
