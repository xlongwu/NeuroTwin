"""Decompose fixed training subjects without modifying training data or models.

python analysis/多算法信号分解.py --output results/训练数据分析/多算法信号分解_新运行

The default subjects/ROIs come from the previous analysis record. Full runs
must be requested explicitly with --scope all. Optional method dependencies
can live outside the project and be supplied using --dependency-path.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import shlex
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.raw_fc_utils import calibrate_raw
from analysis.signal_decomposition import METHODS, Decomposition, decompose, metrics, mvmd
from analysis.author_decomposition import damd, stvmd, source_identity
from analysis.训练数据多尺度分解 import configure_plot
from utils.dataloader import read_mat_array


SOURCES = {
    "FFT": "https://numpy.org/doc/stable/reference/routines.fft.html",
    "STFT": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.stft.html",
    "DWT": "https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html",
    "WPT": "https://pywavelets.readthedocs.io/en/latest/ref/wavelet-packets.html",
    "CWT": "https://pywavelets.readthedocs.io/en/latest/ref/cwt.html",
    "EMD": "https://github.com/laszukdawid/PyEMD",
    "CEEMDAN": "https://pyemd.readthedocs.io/en/latest/ceemdan.html",
    "VMD": "https://doi.org/10.1109/TSP.2013.2288675",
    "MVMD": "https://arxiv.org/abs/1907.04509",
    "EWT": "https://github.com/vrcarva/ewtpy",
    "SSA": "https://doi.org/10.1007/978-3-642-34913-3",
    "SST": "https://github.com/OverLordGoldDragon/ssqueezepy",
    "DAMD": "https://github.com/plustar/Density-based-Adaptive-Mode-Decomposition",
    "STVMD": "https://github.com/plustar/Short-Time-Variational-Mode-Decomposition",
    "DA-GMVMD": "https://pubmed.ncbi.nlm.nih.gov/42848572/",
    "MFDNet": "https://doi.org/10.1002/cpe.70998",
    "FreqMoE": "https://github.com/sunbus100/FreqMoE-main",
    "Learnable Wavelet / Filter Bank": "https://doi.org/10.1002/cpe.70998",
}
OPTIONAL = {"EMD": "PyEMD", "CEEMDAN": "PyEMD", "EWT": "ewtpy", "SST": "ssqueezepy"}


def selected_subjects(args: argparse.Namespace) -> list[dict]:
    previous = json.loads(args.reference.read_text())
    examples = previous["代表序列"]
    selected = []
    for group, split_name in [("HC", "pretrain"), ("MDD", "finetune")]:
        split = json.loads((args.data_root / f"subject_split_{split_name}.json").read_text())
        ids = split["train"]
        if len(set(ids)) != len(ids) or set(ids) & (set(split["val"]) | set(split["test"])):
            raise ValueError(f"duplicate or overlapping train split: {group}")
        if args.scope == "all":
            meta = pd.read_excel(args.data_root / f"Rest-meta-MDD-V1V2-Merged-{group}.xlsx")
            versions = dict(zip(meta.ID.astype(str).str.strip(), meta.Dataset.astype(str)))
            if any(v != ("V2" if sid.startswith("IS") else "V1") for sid, v in versions.items()):
                raise ValueError("version prefix mapping no longer matches merged metadata")
            selected.extend({"队列": group, "版本": versions.get(sid, "V2" if sid.startswith("IS") else "V1"),
                             "被试": sid, "ROI序号从1起": 1} for sid in sorted(ids))
        else:
            for example in examples:
                if example["队列"] == group:
                    if example["被试"] not in ids:
                        raise ValueError(f"reference subject is outside train: {example['被试']}")
                    selected.append(example)
    return sorted(selected, key=lambda row: (row["队列"], row["版本"], row["被试"]))


def method_inventory(selected: list[str], author_roots: dict | None = None) -> pd.DataFrame:
    author_roots = author_roots or {}
    rows = []
    for name, url in SOURCES.items():
        if name == "CWT":
            status, note = "运行", "复 Morlet 时频系数；无离散可加重构，不参与重构误差排名"
        elif name in selected:
            missing = OPTIONAL.get(name)
            status = "缺少依赖" if missing and importlib.util.find_spec(missing) is None else "运行"
            note = f"需要 {missing}" if status == "缺少依赖" else "固定参数描述性分解"
            if name in ("DAMD", "STVMD"):
                status = "运行" if author_roots.get(name) else "缺少作者源码"
                note = "作者DME；逐帧频率秩合成" if name == "DAMD" else "作者动态STVMD；逐ROI独立分解"
                if status != "运行":
                    note = "需通过命令行提供下载后的作者仓库路径"
        elif name in METHODS:
            status, note = "未选择", "本次命令未选择该方法"
        elif name == "DA-GMVMD":
            status, note = "待原始实现", "已核查论文；未确定可运行作者代码和完整分组搜索参数"
        else:
            status, note = "未训练", "需要预测任务及训练后的权重；不能将随机初始化滤波器作为结果"
        rows.append({"算法": name, "状态": status, "说明": note, "来源": url})
    return pd.DataFrame(rows)


def save_result(directory: Path, base: dict, x: np.ndarray, result: Decomposition) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{base['队列']}_{base['被试']}_脑区{base['ROI序号从1起']:03d}.npz",
                        modes=result.modes, residual=x-result.modes.sum(0),
                        labels=np.asarray(result.labels), input=x,
                        metadata=np.asarray(json.dumps(result.metadata, ensure_ascii=False)))


def component_figure(path: Path, x: np.ndarray, outputs: dict, tr: float, title: str) -> None:
    fig, axes = plt.subplots(len(outputs)+1, 1, figsize=(12, 1.8*(len(outputs)+1)),
                             sharex=True, layout="constrained")
    t = np.arange(len(x)) * tr
    axes[0].plot(t, x, color="#333333", lw=.8)
    axes[0].set(ylabel="输入", title="校准后去整段均值；以下分量各自错位显示")
    for ax, (method, result) in zip(axes[1:], outputs.items()):
        scale = max(float(np.std(x)) * 2.5, 1e-12)
        for j, mode in enumerate(result.modes):
            ax.plot(t, mode + j*scale, lw=.65)
        residual = x-result.modes.sum(0)
        j = len(result.modes)
        ax.plot(t, residual+j*scale, lw=.65, color="#888888")
        ax.set(yticks=np.arange(j+1)*scale,
               yticklabels=result.labels+["重构残差"], ylabel=method)
        ax.tick_params(axis="y", labelsize=7)
    axes[-1].set_xlabel("时间（秒）")
    fig.suptitle(title + "｜独立算法成分不表示跨方法一一对应", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def cwt_result(x: np.ndarray, args: argparse.Namespace, output: Path, label: str) -> None:
    frequencies = np.geomspace(max(.005, 1/(len(x)*args.tr)), 1/(2*args.tr), 48)
    wavelet = "cmor1.5-1.0"
    scales = pywt.central_frequency(wavelet) / (frequencies*args.tr)
    coeff, freq = pywt.cwt(x, scales, wavelet, sampling_period=args.tr)
    np.savez_compressed(output / "分解数据" / f"{label}_连续小波系数.npz",
                        coefficients=coeff, frequencies_hz=freq, scales=scales,
                        wavelet=np.asarray(wavelet), tr_seconds=args.tr)
    t = np.arange(len(x))*args.tr
    fig, ax = plt.subplots(figsize=(11, 3.4), layout="constrained")
    mesh = ax.pcolormesh(t, freq, np.abs(coeff)**2, shading="auto", cmap="magma", rasterized=True)
    for side in (np.sqrt(2)*scales*args.tr, t[-1]-np.sqrt(2)*scales*args.tr):
        ax.plot(np.clip(side, 0, t[-1]), freq, "w--", lw=.8)
    ax.set(yscale="log", xlabel="时间（秒）", ylabel="频率（Hz）",
           title=label+"｜连续小波功率；虚线外为保守边界影响区")
    fig.colorbar(mesh, ax=ax, label="未归一化局部功率")
    fig.savefig(output / "图片" / f"{label}_连续小波时频图.pdf")
    plt.close(fig)


def summary_figure(frame: pd.DataFrame, output: Path) -> None:
    # Aggregate ROIs within each subject first. These are selected subjects,
    # not a population estimator or evidence of between-cohort differences.
    grouped = frame.groupby(["队列", "版本", "被试", "算法"], as_index=False).agg(
        {"原生相对重构误差": "mean", "最大绝对成分相关": "mean", "残差能量比": "mean"})
    methods = list(frame["算法"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for key, sub in grouped.groupby(["队列", "版本"]):
        sub = sub.groupby("算法").mean(numeric_only=True).reindex(methods)
        axes[0].plot(methods, np.maximum(sub["原生相对重构误差"], 1e-16), marker="o", label=" ".join(key))
        axes[1].plot(methods, sub["最大绝对成分相关"], marker="o", label=" ".join(key))
    axes[0].set(yscale="log", ylabel="原生相对重构误差（ROI均值）", title="残差单独保留；补残差前统计")
    axes[1].set(ylabel="最大绝对成分相关（ROI均值）", ylim=(0, 1), title="相关越低不必然代表分解越好")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)
    fig.suptitle("同一输入下的算法对照｜参数未优化，不作统一性能排名")
    fig.savefig(output / "图片" / "多算法重构与成分相关对照.pdf")
    plt.close(fig)


def write_report(output: Path, summary: pd.DataFrame, inventory: pd.DataFrame, record: dict) -> None:
    by_method = summary.groupby("算法").agg({"原生相对重构误差": "mean", "残差能量比": "mean",
                                            "原生成分数": "mean", "最大绝对成分相关": "mean"})
    by_method["ROI数"] = summary.groupby("算法").size()
    by_method["未收敛ROI数"] = summary[summary["收敛"] == False].groupby("算法").size().reindex(by_method.index, fill_value=0)
    by_method["原生最大绝对误差"] = summary.groupby("算法")["原生最大绝对误差"].max()
    by_method.to_csv(output / "表格" / "算法总体汇总.csv", encoding="utf-8-sig")
    rows = ["| 算法 | 平均成分数 | 原生相对重构误差 | 残差能量比 | 最大绝对成分相关 | 未收敛ROI数 |",
            "|---|---:|---:|---:|---:|---:|"]
    for method, row in by_method.iterrows():
        rows.append(f"| {method} | {row['原生成分数']:.2f} | {row['原生相对重构误差']:.3g} | "
                    f"{row['残差能量比']:.3g} | {row['最大绝对成分相关']:.3f} | {int(row['未收敛ROI数'])} |")
    pending = inventory[~inventory["状态"].isin(["运行", "未选择"])]
    note = "\n".join(f"- {r.算法}：{r.状态}。{r.说明}。[原始来源]({r.来源})。" for r in pending.itertuples())
    findings = []
    exact = [m for m in ("FFT", "STFT", "DWT", "WPT") if m in by_method.index]
    if exact:
        worst = summary[summary["算法"].isin(exact)]["原生最大绝对误差"].max()
        findings.append(f"{ '、'.join(exact) } 的原生成分可重构输入，最大绝对误差 {worst:.3g}。这符合完整变换重构的预期，不能证明其预测或信号源分离更好。")
    for method in ("EMD", "CEEMDAN", "VMD", "MVMD", "EWT", "SSA", "SST", "DAMD", "STVMD"):
        if method in by_method.index:
            row = by_method.loc[method]
            findings.append(f"{method}：当前参数下，显式残差平均占输入能量 {row['残差能量比']:.2%}，原生相对重构误差的ROI均值为 {row['原生相对重构误差']:.2%}；残差保留，不当作噪声删除。")
    findings.append(f"迭代算法有 {record['未收敛ROI次数']} 次 ROI 记录达到迭代上限仍未满足停止阈值，已在逐脑区表及分解参数中标记；MVMD的同一次联合未收敛会在各ROI重复标记。")
    if "STVMD" in by_method.index and by_method.loc["STVMD", "未收敛ROI数"]:
        failed, total = int(by_method.loc["STVMD", "未收敛ROI数"]), int(by_method.loc["STVMD", "ROI数"])
        findings.append(f"STVMD 有 {failed}/{total} 条序列（{failed/total:.1%}）未满足停止阈值。当前汇总包含这些达到迭代上限的输出，不能视为充分收敛后的算法评价；本次未增加迭代预算或调整参数。")
    if record["实际方法"]:
        findings.append("未完成运行的方法不参与数值对照；本次不据此推荐某个方法优于其他方法。")
    text = f"""# 多算法信号分解结果

## 数据与执行范围

{record['范围说明']}。共 {record['被试数']} 名被试、{len(summary.groupby(['队列','被试','ROI序号从1起']))} 条 ROI 序列。
仅使用固定 train 名单，读取 Raw 目录前 116 个 ROI；TR={record['TR秒']} 秒。
沿用最早 32 TR 校准，再去整段均值。原始数据、训练配置、模型、权重均未修改。
四个代表被试沿用旧分析的确定性选择，不能代表总体或用于比较疾病效应。

## 实际分解结果

{chr(10).join('- '+finding for finding in findings)}

以下为逐 ROI 结果的描述均值；各算法使用同一被试和同一 ROI。
参数未调优、没有干净真值；重构误差与成分相关不能构成算法性能的统一排名。
未收敛计数仅对提供迭代停止诊断的方法有意义；其他方法填 0 不表示使用了相同的收敛判据。
VMD/MVMD 与 STVMD 的带宽参数、对偶步长及目标定义不同，表中误差差异不能解释为同预算下的算法优劣。

{chr(10).join(rows)}

“原生”指算法直接返回成分的和，未加额外重构残差。算法固有趋势与单独保存的显式重构残差有不同标签。
每条序列同时保存输入、原生成分和显式残差，保留误差信息；不能把补残差后的精确重构当作算法优势。
方差比、能量比均未强制归一化；非正交分量存在交叉项，不要求各分量比值加和为 1。
频谱质心与带宽按单边 FFT 的共轭加权能量计算，近零分量的频率和自相关记为空值。

FFT/STFT 使用相同 Hz 频带。STFT 窗长 {record['参数']['window']} TR，局部频率分辨率降低，
低频窄带可能没有可用频点，零成分不代表原始信号在该频带没有能量。
DWT/WPT 为对称延拓的小波重构，标签是尺度或路径，不能当作严格砖墙频带。
SSA 是 Hankel-SVD 后相邻奇异分量两两分组，仅为固定启发式，不保证每对对应真实振荡源。
VMD/MVMD 使用带噪声容限的 tau=0，保留原生误差；MVMD 在同一被试的 ROI 上共享中心频率。
CWT 保存复系数与时频图，不伪造离散逆变换或纳入可加分量重构表。
EWT 使用局部频谱极大值划分 Meyer 滤波器组，执行匹配的分析及合成滤波，比较的是可加重构分量。
SST 使用 Morlet 同步压缩与前后向脊线跟踪，提取 {record['参数']['k']} 条脊线及正负 2 个频点内的系数。
重叠处按最近脊线互斥分配，未覆盖时频系数单独逆变换为“时频余项”；另保留逆变换数值误差。
DAMD 使用作者的 DME（Direct Mode Extraction）与 Silverman 带宽估计，不预设模态数；
每帧聚类结果按频率排序、将同一秩的系数合成时间分量，缺失秩补零，不做轨迹匹配。
因此“瞬时频率秩”不是已验证的连续物理模态；逐帧模态数与内部中心频率另存于参数记录。
STVMD 使用作者动态版本方程，{record['参数']['window']} TR Hamming 窗、alpha=50、tau=1e-5，逐 ROI 独立分解。
作者 README 提到的 paste.txt 当前不存在；实现实际从 main_STVMD.ipynb 的导入、缓冲函数与类定义单元导出，
不执行 notebook 的实验单元。为缩短批处理，动态更新仅将通道/时间帧循环向量化，
保留作者的首中心固定值、停止条件、返回上一迭代缓冲区及逐帧排序方式，并与原实现做数值一致性检查。
作者的 STVMD/DAMD 内部中心频率网格是 (频点序号+1)/频点数，参数中保持原值，不将其直接标注为 Hz；
表格中的 Hz 频谱质心、峰值和带宽统一由最终时间分量重新计算。
CEEMDAN 的 {record['参数']['trials']} 次集合与 seed={record['参数']['seed']} 用于本次固定参数对照，未检查噪声集合大小或多随机种子稳定性。
所有分解都是整段描述性处理；不能先整段分解再切预测窗口用于训练或宣称预测效果提升。

## 未完成运行的方法

{note or '本次选择的方法均已运行。'}

## 输出与复现

- [算法运行状态和原始来源](../表格/算法执行清单.csv)
- [算法总体汇总](../表格/算法总体汇总.csv)：全部算法的主要指标、ROI数和未收敛计数集中在同一张表中
- [逐脑区算法指标](../表格/逐脑区算法指标.csv)、[逐脑区成分指标](../表格/逐脑区成分指标.csv)
- [分算法成分汇总](../表格/分算法成分汇总.csv)：按方法及成分标签整理方差、中心频率、带宽和自相关
- [逐被试算法汇总](../表格/逐被试算法汇总.csv)、[分解参数](分解参数.json)、[分析记录](分析记录.json)
- [重构与成分相关对照图](../图片/多算法重构与成分相关对照.pdf)
- 分解数据按算法保存在 `../分解数据/`，NPZ 的维度为成分×时间，ROI 序号从 1 起；`allow_pickle=False` 可读取。

复现脚本：`analysis/多算法信号分解.py`，核心算法：`analysis/signal_decomposition.py`。
在仓库根目录执行以下命令，并使用一个新的输出目录，避免覆盖结果：

```bash
{record['复现命令']}
```

已完成本记录所列范围的实际分解与有限值/维度检查；没有训练预测模型，也没有做参数搜索、稳定性重复实验或全训练集效果评价。
软件版本、输入文件 SHA256、实际参数、未收敛情况可在 JSON 与 CSV 中检查。
临时依赖和作者代码位于命令行指定目录；清理临时目录后需按软件版本与作者 commit 重建。
"""
    (output / "说明" / "多算法分解分析报告.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path, default=Path(
        "results/训练数据分析/时序多尺度分解_20261107/说明/分析记录.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=["representatives", "all"], default="representatives")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--roi", type=int, nargs="+", help="1-based ROI IDs; default all 116")
    parser.add_argument("--dependency-path", type=Path, action="append", default=[])
    parser.add_argument("--damd-root", type=Path, help="downloaded DAMD author repository")
    parser.add_argument("--stvmd-root", type=Path, help="downloaded STVMD author repository")
    parser.add_argument("--tr", type=float, default=2.)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--wavelet", default="db4")
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=2000.)
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    if args.tr != 2. or min(args.k, args.trials, args.max_iter, args.level) < 1 or args.window < 4:
        parser.error("this BOLD analysis requires TR=2 and positive mode/trial/iteration/level settings")
    if args.alpha <= 0 or args.tol <= 0:
        parser.error("alpha and tol must be positive")
    roi_ids = np.asarray(sorted(set(args.roi or range(1, 117))), dtype=int)
    if roi_ids.min() < 1 or roi_ids.max() > 116:
        parser.error("ROI IDs must lie in 1..116")
    for path in args.dependency_path:
        sys.path.insert(0, str(path.resolve()))
    author_roots = {name: path for name, path in [("DAMD", args.damd_root), ("STVMD", args.stvmd_root)] if path}
    if args.damd_root:
        if not (args.damd_root / "V1/damd/core/decomposition.py").is_file():
            raise FileNotFoundError("DAMD repository must contain V1/damd/core/decomposition.py")
        sys.path.insert(0, str((args.damd_root / "V1").resolve()))
    if args.stvmd_root and not (args.stvmd_root / "main_STVMD.ipynb").is_file():
        raise FileNotFoundError("STVMD repository must contain main_STVMD.ipynb")
    if args.output.exists():
        raise FileExistsError("output already exists; choose a new directory to preserve previous results")
    subjects = selected_subjects(args)
    inventory = method_inventory(args.methods, author_roots)
    active = [name for name in args.methods if inventory.set_index("算法").loc[name, "状态"] == "运行"]
    if not active:
        raise RuntimeError("no selected methods are available")
    for directory in ["图片", "表格", "说明", "分解数据"]:
        (args.output / directory).mkdir(parents=True)
    configure_plot()
    summary_rows, component_rows, quality_rows, parameters, hashes = [], [], [], [], {}
    settings = {name: getattr(args, name) for name in
                ["k", "wavelet", "level", "window", "alpha", "tol", "max_iter", "trials", "seed"]}
    for subject in subjects:
        base = {key: subject[key] for key in ["队列", "版本", "被试"]}
        path = args.data_root / "Raw" / base["队列"] / f"ROISignals_{base['被试']}.mat"
        raw = read_mat_array(path, preferred_keys=["ROISignals", "Data"])
        if raw.ndim != 2 or raw.shape[1] < 116 or len(raw) < 64:
            raise ValueError(f"unexpected BOLD shape: {path}: {raw.shape}")
        raw = raw[:, :116]
        valid = np.isfinite(raw).all(0) & (np.std(raw, axis=0) > 1e-10)
        use = roi_ids[valid[roi_ids-1]]
        quality_rows.append({**base, "TR数": len(raw), "请求ROI数": len(roi_ids), "有效ROI数": len(use),
                             "排除ROI序号": json.dumps(roi_ids[~valid[roi_ids-1]].tolist())})
        if not len(use):
            raise ValueError(f"no valid selected ROI: {path}")
        hashes[str(path.relative_to(args.data_root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        x = calibrate_raw(raw[:, use-1]).astype(float)
        x -= x.mean(0)
        label = f"{base['队列']}_{base['版本']}_{base['被试']}"
        np.savez_compressed(args.output / "分解数据" / f"{label}_输入与坐标.npz", input=x,
                            roi_ids=use, time_seconds=np.arange(len(x))*args.tr,
                            calibration_mean=raw[:32, use-1].astype(np.float32).mean(0),
                            calibration_scale=np.sqrt(raw[:32, use-1].astype(np.float32).var(0)+1e-6))
        representative = int(subject["ROI序号从1起"])
        representative = representative if representative in use else int(use[0])
        display = {}
        for method in active:
            started = time.perf_counter()
            if method == "MVMD":
                joint = mvmd(x, args.k, args.alpha, args.tol, args.max_iter)
                joint.metadata["centres_hz"] = [v/args.tr for v in joint.metadata["centres_cycles_per_sample"]]
                results = [Decomposition(joint.modes[:, :, col], joint.labels, joint.metadata)
                           for col in range(len(use))]
            elif method == "DAMD":
                results = [damd(x[:, col], args.damd_root, window=args.window) for col in range(len(use))]
            elif method == "STVMD":
                results = []
                for col in range(len(use)):
                    results.append(stvmd(x[:, col], args.stvmd_root, k=args.k, window=args.window,
                                         tol=args.tol, max_iter=args.max_iter))
                    if (col+1) % 16 == 0:
                        print(f"{label} STVMD: {col+1}/{len(use)} ROI", flush=True)
            else:
                results = [decompose(x[:, col], method, 1/args.tr, **settings)
                           for col in range(len(use))]
            elapsed = time.perf_counter()-started
            for col, result in enumerate(results):
                item = {**base, "ROI序号从1起": int(use[col]), "算法": method}
                measures, components = metrics(x[:, col], result, 1/args.tr)
                summary_rows.append({**item, **measures, "被试算法耗时秒": elapsed,
                                     "收敛": result.metadata.get("converged", None)})
                component_rows.extend({**item, **row} for row in components)
                parameters.append({**item, **result.metadata})
                save_result(args.output / "分解数据" / method, item, x[:, col], result)
                if use[col] == representative:
                    display[method] = result
            print(f"{label} {method}: {len(use)} ROI, {elapsed:.2f}s", flush=True)
        # Split the method grid into readable pages rather than a huge figure.
        keys = list(display)
        for start in range(0, len(keys), 4):
            subset = {key: display[key] for key in keys[start:start+4]}
            component_figure(args.output / "图片" / f"{label}_脑区{representative}_分解对照{start//4+1}.pdf",
                             x[:, list(use).index(representative)], subset, args.tr,
                             label+f"｜ROI {representative}")
        cwt_result(x[:, list(use).index(representative)], args, args.output, label)
    summary, components = pd.DataFrame(summary_rows), pd.DataFrame(component_rows)
    summary.to_csv(args.output / "表格" / "逐脑区算法指标.csv", index=False, encoding="utf-8-sig")
    components.to_csv(args.output / "表格" / "逐脑区成分指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quality_rows).to_csv(args.output / "表格" / "输入数据质量.csv", index=False, encoding="utf-8-sig")
    inventory.to_csv(args.output / "表格" / "算法执行清单.csv", index=False, encoding="utf-8-sig")
    numeric = ["原生成分数", "原生相对重构误差", "残差能量比", "最大绝对成分相关", "成分方差比之和"]
    summary.groupby(["队列", "版本", "被试", "算法"])[numeric].mean().reset_index().to_csv(
        args.output / "表格" / "逐被试算法汇总.csv", index=False, encoding="utf-8-sig")
    comp_numeric = ["方差比", "能量比", "频谱质心Hz", "频谱均方根带宽Hz", "峰值频率Hz", "一阶自相关"]
    components.groupby(["算法", "成分"])[comp_numeric].agg(["mean", "median", "count"]).to_csv(
        args.output / "表格" / "分算法成分汇总.csv", encoding="utf-8-sig")
    summary_figure(summary, args.output)
    for name in ["subject_split_pretrain.json", "subject_split_finetune.json"]:
        hashes[name] = hashlib.sha256((args.data_root/name).read_bytes()).hexdigest()
    versions = {}
    for name in ["numpy", "scipy", "pandas", "PyWavelets", "EMD-signal", "ewtpy", "ssqueezepy", "vmdpy", "numba", "tqdm"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    repeat_args = list(sys.argv[1:])
    repeat_args[repeat_args.index("--output")+1] = "results/训练数据分析/多算法信号分解_新运行"
    record = {"范围说明": "沿用旧分析的HC/MDD各版本四个代表被试" if args.scope == "representatives" else "全部固定训练名单",
              "被试数": len(subjects), "TR秒": args.tr, "请求方法": args.methods,
              "实际方法": active, "参数": settings, "软件版本": versions,
              "作者源码": {name: source_identity(root, "main_STVMD.ipynb" if name == "STVMD" else "V1/damd/core/decomposition.py")
                           for name, root in author_roots.items()},
              "输入SHA256": hashes, "参考记录SHA256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "未收敛ROI次数": int((summary["收敛"] == False).sum()),
              "复现命令": "SSQ_PARALLEL=0 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/neurotwin-mpl "
                            "python analysis/多算法信号分解.py " + shlex.join(repeat_args)}
    # Store exact arguments separately; paths are user-supplied, not embedded defaults.
    record["命令行参数"] = [str(a) for a in sys.argv[1:]]
    record["代码SHA256"] = {str(path.relative_to(Path(__file__).resolve().parents[1])):
                            hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in [Path(__file__).resolve(),
                                         Path(__file__).with_name("signal_decomposition.py").resolve(),
                                         Path(__file__).with_name("author_decomposition.py").resolve()]}
    (args.output / "说明" / "分解参数.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2))
    (args.output / "说明" / "分析记录.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    write_report(args.output, summary, inventory, record)
    print(json.dumps({"output": str(args.output), "methods": active,
                      "pending": inventory[inventory['状态'] != '运行'][['算法', '状态']].to_dict('records')},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
