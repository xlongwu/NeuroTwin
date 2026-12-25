#!/usr/bin/env bash
# 唯一训练入口，默认使用 configs/neurotwin.json（基础概率基线）；传入 CONFIG=configs/experiments/local_osc_calibrated.json 可训练局域复振子与共享阻尼校准方案。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mode="${1:?用法: bash scripts/train.sh pretrain|finetune [main.py 参数]}"
shift
case "$mode" in pretrain|finetune) ;; *) echo "未知训练阶段: $mode" >&2; exit 1 ;; esac
export TMPDIR="$ROOT/.runtime_tmp"
mkdir -p "$TMPDIR"
export TORCH_SHARING_STRATEGY=file_system
command=("${PYTHON:-python}" -u main.py --mode "$mode")
[[ -z "${CONFIG:-}" ]] || command+=(--config "$CONFIG")
[[ -z "${DATA_ROOT:-}" ]] || command+=(--data_root "$DATA_ROOT")
[[ -z "${DEVICE:-}" ]] || command+=(--device "$DEVICE")
[[ -z "${CHECKPOINT_DIR:-}" ]] || command+=(--checkpoint_dir "$CHECKPOINT_DIR")
[[ -z "${RESUME:-}" ]] || command+=(--resume "$RESUME")
if [[ "${SAVE_TRAINING_STATE:-True}" == False ]]; then command+=(--no_save_training_state); else command+=(--save_training_state); fi
if [[ "$mode" == finetune && -n "${HC_WEIGHT:-}" ]]; then command+=(--pretrained_weight "$HC_WEIGHT"); fi
if [[ "${EVAL_AFTER_TRAIN:-True}" == False ]]; then command+=(--no_eval_after_train); fi
exec "${command[@]}" "$@"
