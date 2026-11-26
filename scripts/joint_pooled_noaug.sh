#!/usr/bin/env bash
# HC+MDD 合并训练（随机初始化、共享 hc3），关闭全部训练期数据增强。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${DATA_ROOT:?请设置 DATA_ROOT 指向含 AAL116_data 与条件表的数据根目录}"
: "${OUT:?请设置 OUT 指向新的运行目录，例如 checkpoints/HC_MDD联合无增强_20261123}"
export TMPDIR="$ROOT/.runtime_tmp"
mkdir -p "$TMPDIR"
export TORCH_SHARING_STRATEGY=file_system
command=("${PYTHON:-python}" -u -m train.joint_pooled
         --data-root "$DATA_ROOT" --out "$OUT" --no_augmentation)
[[ -z "${DEVICE:-}" ]] || command+=(--device "$DEVICE")
exec "${command[@]}" "$@"
