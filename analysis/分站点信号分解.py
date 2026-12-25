"""Site/cohort-stratified training-sample decomposition and descriptive analysis.

python analysis/分站点信号分解.py --per-site 5 --workers 16 \
  --output results/训练数据分析/多算法信号分解_站点运行 \
  --dependency-path <dependencies> --damd-root <DAMD> --stvmd-root <STVMD>

Subject/method archives contain every selected ROI. Per-subject CSV shards
are written incrementally so a long run can resume without recomputing subjects.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.signal_decomposition import METHODS, Decomposition, decompose, metrics, mvmd
from analysis.author_decomposition import damd, stvmd, source_identity
from analysis.raw_fc_utils import calibrate_raw
from utils.dataloader import read_mat_array

pipeline = importlib.import_module("analysis.多算法信号分解")
METRIC_COLUMNS = ["原生成分数", "原生相对重构误差", "残差能量比", "最大绝对成分相关", "成分方差比之和"]


def site_sample(candidates: list[dict], quota: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample each observed site/cohort stratum by deterministic hash order."""
    if quota < 1:
        raise ValueError("per-site quota must be positive")
    frame = pd.DataFrame(candidates).copy()
    if frame.duplicated(["队列", "被试"]).any():
        raise ValueError("duplicate candidate subject")
    frame["站点"] = frame["被试"].str.split("-").str[0]
    frame["抽样排序值"] = [hashlib.sha256(f"{seed}:{g}:{s}".encode()).hexdigest()
                             for g, s in zip(frame["队列"], frame["被试"])]
    ranked = frame.sort_values(["站点", "队列", "抽样排序值"])
    sampled = ranked.groupby(["站点", "队列"], sort=False).head(quota).copy()
    sampled["层内序号"] = sampled.groupby(["站点", "队列"]).cumcount()+1
    total = frame.groupby(["站点", "队列"]).size()
    taken = sampled.groupby(["站点", "队列"]).size()
    coverage = []
    for site in sorted(frame["站点"].unique()):
        for group in ("HC", "MDD"):
            n, k = int(total.get((site, group), 0)), int(taken.get((site, group), 0))
            coverage.append({"站点": site, "队列": group,
                             "版本": "V2" if site.startswith("IS") else "V1",
                             "训练人数": n, "抽样人数": k,
                             "抽样比例": k/n if n else np.nan,
                             "说明": "无该队列训练样本" if not n else "不足配额则全取" if n < quota else "固定种子无放回抽样"})
    return sampled.reset_index(drop=True), pd.DataFrame(coverage)


def site_aggregates(subjects: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ROIs have already been averaged within subject; each site gets one vote."""
    columns = METRIC_COLUMNS + (["未收敛ROI比例"] if "未收敛ROI比例" in subjects else [])
    within = subjects.groupby(["站点", "队列", "版本", "算法"], as_index=False)[columns].mean()
    within["被试数"] = subjects.groupby(["站点", "队列", "版本", "算法"]).size().to_numpy()
    # First average cohorts available at a site, then average sites. HC-only
    # sites count once, just as sites with both cohorts count once.
    sites = within.groupby(["站点", "算法"], as_index=False)[columns].mean()
    overall = sites.groupby("算法")[columns].agg(["mean", "median", "std", "count"])
    overall.columns = [f"{name}_站点{stat}" for name, stat in overall.columns]
    overall = overall.join(subjects.groupby("算法")[METRIC_COLUMNS].mean().add_suffix("_被试mean"))
    return within, overall.reset_index()


def site_figure(within: pd.DataFrame, output: Path) -> None:
    from matplotlib.colors import LogNorm
    plt = pipeline.plt
    frame = within.assign(站点队列=within["站点"]+" "+within["队列"])
    matrix = frame.pivot(index="站点队列", columns="算法", values="原生相对重构误差")
    values = np.maximum(matrix.to_numpy(float), 1e-16)
    fig, ax = plt.subplots(figsize=(13, max(6, len(matrix)*.21)), layout="constrained")
    mesh = ax.imshow(values, aspect="auto", cmap="viridis", norm=LogNorm(vmin=1e-16, vmax=max(1e-15, float(values.max()))))
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=7)
    ax.set(title="逐站点队列的算法重构误差｜先ROI平均，再被试等权", xlabel="算法", ylabel="站点前缀与队列")
    fig.colorbar(mesh, ax=ax, label="原生相对重构误差（未补余项，对数色标）", shrink=.5)
    fig.savefig(output/"图片/站点队列算法重构误差.pdf")
    plt.close(fig)


def configure_paths(options: dict) -> None:
    for path in options["dependency_path"]:
        if path not in sys.path:
            sys.path.insert(0, path)
    damd_path = str(Path(options["damd_root"]) / "V1")
    if damd_path not in sys.path:
        sys.path.insert(0, damd_path)


def subject_job(subject: dict, options: dict) -> dict:
    configure_paths(options)
    output = Path(options["output"])
    tag = f"{subject['队列']}_{subject['被试']}"
    shard = output / "中间产物" / tag
    marker = shard / "完成记录.json"
    if marker.exists():
        return json.loads(marker.read_text())
    shard.mkdir(parents=True, exist_ok=True)
    base = {key: subject[key] for key in ("队列", "版本", "被试", "站点")}
    path = Path(options["data_root"]) / "Raw" / base["队列"] / f"ROISignals_{base['被试']}.mat"
    raw = read_mat_array(path, preferred_keys=["ROISignals", "Data"])
    if raw.ndim != 2 or raw.shape[1] < 116 or len(raw) < 64:
        raise ValueError(f"unexpected BOLD shape: {path}: {raw.shape}")
    raw = raw[:, :116]
    valid = np.isfinite(raw).all(0) & (np.std(raw, axis=0) > 1e-10)
    ids = np.flatnonzero(valid)+1
    if not len(ids):
        raise ValueError(f"no valid ROI: {path}")
    x = calibrate_raw(raw[:, valid]).astype(float)
    removed_mean = x.mean(0)
    x -= removed_mean
    settings = options["settings"]
    summary_rows, component_rows = [], []
    started = time.perf_counter()
    display = {}
    for method in options["methods"]:
        method_started = time.perf_counter()
        if method == "MVMD":
            joint = mvmd(x, settings["k"], settings["alpha"], settings["tol"], settings["max_iter"])
            results = [Decomposition(joint.modes[:, :, col], joint.labels, joint.metadata) for col in range(len(ids))]
        elif method == "DAMD":
            results = [damd(x[:, col], Path(options["damd_root"]), window=settings["window"]) for col in range(len(ids))]
        elif method == "STVMD":
            results = [stvmd(x[:, col], Path(options["stvmd_root"]), k=settings["k"], window=settings["window"],
                             tol=settings["tol"], max_iter=settings["max_iter"]) for col in range(len(ids))]
        else:
            results = [decompose(x[:, col], method, .5, **settings) for col in range(len(ids))]
        elapsed = time.perf_counter()-method_started
        payload = {"input": x, "roi_ids": ids, "removed_mean": removed_mean,
                   "time_seconds": np.arange(len(x))*2., "method": np.asarray(method)}
        for col, result in enumerate(results):
            item = {**base, "ROI序号从1起": int(ids[col]), "算法": method}
            measures, parts = metrics(x[:, col], result, .5)
            summary_rows.append({**item, **measures, "收敛": result.metadata.get("converged", None),
                                 "被试算法耗时秒": elapsed})
            component_rows.extend({**item, **part} for part in parts)
            key = f"roi_{ids[col]:03d}"
            payload[f"{key}_modes"] = result.modes
            payload[f"{key}_residual"] = x[:, col]-result.modes.sum(0)
            payload[f"{key}_labels"] = np.asarray(result.labels)
            payload[f"{key}_metadata"] = np.asarray(json.dumps(result.metadata, ensure_ascii=False))
            if subject["绘图"] and col == 0:
                display[method] = result
        target = output / "分解数据" / method
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / f"{tag}_全部脑区分解.npz", **payload)
    pd.DataFrame(summary_rows).to_csv(shard / "算法指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(component_rows).to_csv(shard / "成分指标.csv", index=False, encoding="utf-8-sig")
    if subject["绘图"]:
        pipeline.configure_plot()
        keys = list(display)
        for start in range(0, len(keys), 4):
            pipeline.component_figure(output / "图片" / f"{tag}_分解对照{start//4+1}.pdf", x[:, 0],
                                      {key: display[key] for key in keys[start:start+4]}, 2.,
                                      f"{base['站点']} {base['队列']}｜{base['被试']}｜ROI {ids[0]}")
        pipeline.cwt_result(x[:, 0], SimpleNamespace(tr=2.), output, tag)
    record = {**base, "TR数": len(x), "有效ROI数": len(ids),
              "排除ROI序号": (np.flatnonzero(~valid)+1).tolist(),
              "输入SHA256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "耗时秒": time.perf_counter()-started}
    marker.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def combine_csv(paths: list[Path], destination: Path) -> None:
    """Append shards without loading all component rows into memory."""
    with destination.open("wb") as target:
        for i, path in enumerate(paths):
            with path.open("rb") as source:
                if i:
                    source.readline()
                import shutil
                shutil.copyfileobj(source, target)


def component_aggregates(output: Path, manifest: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    """Aggregate saved components without treating absent modes as observed Hz=0.

    Missing IMF/rank labels contribute zero energy; frequency summaries are
    conditional on an active corresponding component. ROIs are averaged within
    subject before cohort/site aggregation.
    """
    keys = ["站点", "队列", "版本", "被试", "算法", "成分"]
    values = ["方差比", "能量比", "频谱质心Hz", "频谱均方根带宽Hz", "一阶自相关"]
    pieces = []
    for chunk in pd.read_csv(output/"表格/逐脑区成分指标.csv", usecols=keys+values, chunksize=200000):
        pieces.append(chunk.groupby(keys)[values].agg(["sum", "count"]))
    combined = pd.concat(pieces).groupby(level=keys).sum()
    observed = combined.index.to_frame(index=False)
    labels = observed[["算法", "成分"]].drop_duplicates()
    grid = manifest[["站点", "队列", "版本", "被试"]].merge(labels, how="cross")
    grid_index = pd.MultiIndex.from_frame(grid[keys])
    combined = combined.reindex(grid_index)
    subject = grid.copy()
    roi_numbers = quality.set_index(["队列", "被试"])["有效ROI数"]
    denominators = np.array([roi_numbers.loc[(r.队列, r.被试)] for r in grid.itertuples()])
    for name in values:
        if name in ("方差比", "能量比"):
            subject[name] = combined[(name, "sum")].fillna(0).to_numpy()/denominators
        else:
            subject[name] = (combined[(name, "sum")]/combined[(name, "count")].replace(0, np.nan)).to_numpy()
    subject["活跃ROI数"] = combined[("频谱质心Hz", "count")].fillna(0).to_numpy(int)
    subject.to_csv(output/"表格/逐被试成分汇总.csv", index=False, encoding="utf-8-sig")
    within = subject.groupby(["站点", "队列", "版本", "算法", "成分"], as_index=False)[values].mean()
    within.to_csv(output/"表格/站点队列成分汇总.csv", index=False, encoding="utf-8-sig")
    sites = within.groupby(["站点", "算法", "成分"], as_index=False)[values].mean()
    overall = sites.groupby(["算法", "成分"])[values].agg(["mean", "median", "std", "count"])
    overall.columns = [f"{name}_站点{stat}" for name, stat in overall.columns]
    overall.reset_index().to_csv(output/"表格/分算法成分汇总.csv", index=False, encoding="utf-8-sig")
    return within


def component_figures(within: pd.DataFrame, output: Path) -> None:
    from analysis.signal_decomposition import frequency_labels
    plt = pipeline.plt
    labels = frequency_labels(.5)
    for group in ["HC", "MDD"]:
        data = within[(within["算法"] == "FFT") & (within["队列"] == group) & within["成分"].isin(labels)]
        if data.empty:
            continue
        matrix = data.pivot(index="站点", columns="成分", values="方差比").reindex(columns=labels)*100
        fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
        bottom = np.zeros(len(matrix))
        for name in labels:
            ax.bar(matrix.index, matrix[name], bottom=bottom, label=name)
            bottom += matrix[name].to_numpy()
        ax.set(ylim=(0, 100), ylabel="输入方差占比（%）", xlabel="站点前缀")
        ax.set_title(f"{group}逐站点FFT频带方差分配｜先ROI平均，再站点内被试等权", pad=34)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.legend(ncol=len(labels), fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.01))
        fig.savefig(output/"图片"/f"{group}分站点频带方差分配.pdf")
        plt.close(fig)


def finish(output: Path, manifest: pd.DataFrame, coverage: pd.DataFrame, options: dict, records: list[dict]) -> None:
    shards = [output / "中间产物" / f"{r['队列']}_{r['被试']}" for r in manifest.to_dict("records")]
    combine_csv([s/"算法指标.csv" for s in shards], output/"表格/逐脑区算法指标.csv")
    combine_csv([s/"成分指标.csv" for s in shards], output/"表格/逐脑区成分指标.csv")
    summary = pd.read_csv(output/"表格/逐脑区算法指标.csv")
    subject = summary.groupby(["站点", "队列", "版本", "被试", "算法"], as_index=False)[METRIC_COLUMNS].mean()
    convergence = summary.assign(未收敛=(summary["收敛"] == False)).groupby(["队列", "被试", "算法"])["未收敛"].mean()
    subject["未收敛ROI比例"] = [convergence.loc[(r.队列, r.被试, r.算法)] for r in subject.itertuples()]
    subject.to_csv(output/"表格/逐被试算法汇总.csv", index=False, encoding="utf-8-sig")
    within, overall = site_aggregates(subject)
    within.to_csv(output/"表格/站点队列算法汇总.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(output/"表格/站点等权算法汇总.csv", index=False, encoding="utf-8-sig")
    both = coverage[coverage["抽样人数"] > 0].groupby("站点").size()
    common = within[within["站点"].isin(both[both == 2].index)]
    common.groupby(["队列", "版本", "算法"])[METRIC_COLUMNS].mean().reset_index().to_csv(
        output/"表格/共同站点队列描述.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(records).sort_values(["站点", "队列", "被试"]).to_csv(
        output/"表格/输入数据质量.csv", index=False, encoding="utf-8-sig")
    record = {"范围说明": f"站点×HC/MDD分层，每层至多{options['per_site']}名训练被试，种子{options['seed']}",
              "被试数": len(manifest), "TR秒": 2., "实际方法": options["methods"], "参数": options["settings"],
              "未收敛ROI次数": int((summary["收敛"] == False).sum()), "站点数": int(manifest["站点"].nunique()),
              "ROI序列数": int(sum(r["有效ROI数"] for r in records)), "抽样规则": "层内按SHA256(seed:cohort:subject)排序，无放回取前N；站点使用ID前缀，不跨版本合并",
              "汇总口径": "先ROI平均得到被试指标，再站点队列内被试等权，再站点内可用队列等权，最后站点等权；ROI不作为独立被试",
              "作者源码": {name: source_identity(Path(options[key]), entry) for name, key, entry in [
                  ("DAMD", "damd_root", "V1/damd/core/decomposition.py"), ("STVMD", "stvmd_root", "main_STVMD.ipynb")]},
              "切分SHA256": {name: hashlib.sha256((Path(options['data_root'])/name).read_bytes()).hexdigest()
                              for name in ["subject_split_pretrain.json", "subject_split_finetune.json"]},
              "复现命令": "SSQ_PARALLEL=0 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/neurotwin-mpl python analysis/分站点信号分解.py "+shlex.join(sys.argv[1:])}
    (output/"说明/分析记录.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    inventory = pd.read_csv(output/"表格/算法执行清单.csv")
    pipeline.write_report(output, summary, inventory, record)
    pipeline.configure_plot()
    pipeline.summary_figure(summary, output)
    site_figure(within, output)
    component_within = component_aggregates(output, manifest, pd.DataFrame(records))
    component_figures(component_within, output)
    report = output/"说明/多算法分解分析报告.md"
    text = report.read_text().replace("四个代表被试沿用旧分析的确定性选择，不能代表总体或用于比较疾病效应。",
        "站点定义为被试ID前缀；merged表没有独立站点字段，不推定V1/V2同编号为同一物理中心。\n"
        "只抽固定训练名单；各层无放回、结果不依赖输入文件遍历顺序。抽样人数不是全训练集，不能解释为疾病效应。")
    text += "\n## 分站点抽样与汇总\n\n"
    text += f"覆盖{record['站点数']}个站点前缀、{len(within.groupby(['站点','队列']))}个非空站点队列层，共{len(manifest)}名被试、{record['ROI序列数']}条ROI序列。\n"
    text += "主文前表为逐ROI描述均值；研究汇总请使用下方站点等权表。ROI先在被试内平均，避免伪增样本量。\n\n"
    text += "| 算法 | 站点等权原生重构误差 | 站点等权残差能量比 | 站点数 |\n|---|---:|---:|---:|\n"
    for row in overall.to_dict("records"):
        text += f"| {row['算法']} | {row['原生相对重构误差_站点mean']:.4g} | {row['残差能量比_站点mean']:.4g} | {int(row['残差能量比_站点count'])} |\n"
    text += "\n[抽样被试清单](../表格/抽样被试清单.csv)、[站点覆盖](../表格/站点抽样覆盖.csv)、[逐站点队列结果](../表格/站点队列算法汇总.csv)、[站点等权结果](../表格/站点等权算法汇总.csv)、[共同站点队列描述](../表格/共同站点队列描述.csv)。\n\n"
    text += "只有HC的站点保留在覆盖与总体站点结果中，不纳入共同站点队列描述；不补造缺失MDD样本。\n"
    text += "[逐站点队列重构误差图](../图片/站点队列算法重构误差.pdf)使用固定参数的原生误差；颜色差异不表示生理源分离或预测效果优劣。\n"
    text += "分量按被试×算法归档，每份NPZ包含该被试全部有效ROI，键如 `roi_001_modes`、`roi_001_residual`、`roi_001_labels`、`roi_001_metadata`；不写入训练数据。\n"
    text += "\n[逐被试成分](../表格/逐被试成分汇总.csv)、[逐站点队列成分](../表格/站点队列成分汇总.csv)、[站点等权成分](../表格/分算法成分汇总.csv)。"
    text += "自适应方法缺失的模态在能量/方差汇总中按零处理，频率与自相关仅在对应活跃分量中平均，不将缺失分量当作0Hz。\n"
    report.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path, default=Path("results/训练数据分析/时序多尺度分解_20261107/说明/分析记录.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-site", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dependency-path", type=Path, action="append", default=[])
    parser.add_argument("--damd-root", type=Path, required=True)
    parser.add_argument("--stvmd-root", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if args.per_site < 1 or args.workers < 1:
        parser.error("per-site and workers must be positive")
    candidates = pipeline.selected_subjects(SimpleNamespace(data_root=args.data_root, reference=args.reference, scope="all"))
    manifest, coverage = site_sample(candidates, args.per_site, args.seed)
    # One deterministic illustrated subject per cohort/version; all sampled
    # subjects and all ROIs still enter numerical analysis.
    manifest["绘图"] = False
    for _, sub in manifest.groupby(["队列", "版本"]):
        manifest.loc[sub.sort_values("抽样排序值").index[0], "绘图"] = True
    options = {"data_root": str(args.data_root), "output": str(args.output), "per_site": args.per_site,
               "seed": args.seed, "methods": args.methods, "dependency_path": [str(p.resolve()) for p in args.dependency_path],
               "damd_root": str(args.damd_root.resolve()), "stvmd_root": str(args.stvmd_root.resolve()),
               "settings": dict(k=4, wavelet="db4", level=3, window=64, alpha=2000., tol=1e-7,
                                max_iter=500, trials=20, seed=args.seed)}
    configure_paths(options)
    inventory = pipeline.method_inventory(args.methods, {"DAMD": args.damd_root, "STVMD": args.stvmd_root})
    if any(inventory.set_index("算法").loc[m, "状态"] != "运行" for m in args.methods):
        raise RuntimeError("selected method dependency/source missing; check algorithm inventory")
    contract = {**options, "manifest": manifest.to_dict("records")}
    contract_path = args.output/"说明/运行参数.json"
    if args.output.exists():
        if not args.resume or json.loads(contract_path.read_text()) != contract:
            raise FileExistsError("output exists; resume requires exactly the same sample/settings")
    else:
        for name in ["说明", "表格", "图片", "分解数据", "中间产物"]:
            (args.output/name).mkdir(parents=True, exist_ok=True)
        contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2))
    manifest.to_csv(args.output/"表格/抽样被试清单.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(args.output/"表格/站点抽样覆盖.csv", index=False, encoding="utf-8-sig")
    inventory.to_csv(args.output/"表格/算法执行清单.csv", index=False, encoding="utf-8-sig")
    print(f"sample={len(manifest)}, sites={manifest['站点'].nunique()}, strata={(coverage['抽样人数']>0).sum()}, workers={args.workers}", flush=True)
    if args.prepare_only:
        return
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(subject_job, row, options) for row in manifest.to_dict("records")]
        for future in as_completed(futures):
            row = future.result()
            records.append(row)
            print(f"completed {len(records)}/{len(manifest)}: {row['队列']} {row['被试']} ({row['耗时秒']:.1f}s)", flush=True)
    finish(args.output, manifest, coverage, options, records)
    print(f"complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
