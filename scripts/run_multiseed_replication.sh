#!/usr/bin/env bash
set -euo pipefail

# Serial execution of replication seeds (2025, 2026) on the target device.
# Strictly preserves configs/experiments/local_osc_calibrated.json and changes ONLY --seed.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-/home/user/Neurotwin_data}"
DEVICE="${DEVICE:-cuda:1}"
CONFIG="configs/experiments/local_osc_calibrated.json"
CKPT_BASE="${CKPT_BASE:-checkpoints/NeuroTwin_V9_多随机种子}"
OUT_BASE="${OUT_BASE:-results/NeuroTwin_V9_最终验证/多随机种子验证}"
mkdir -p "$CKPT_BASE" "$OUT_BASE/中间产物" "$OUT_BASE/说明"

run_seed() {
  local TAG="$1"
  local SEED="$2"
  local SDIR="$CKPT_BASE/${TAG}_${SEED}"
  local RDIR="$OUT_BASE/中间产物/${TAG}_${SEED}_校准参考"
  mkdir -p "$SDIR" "$RDIR"

  echo "=========================================="
  echo "[$(date '+%F %T')] START ${TAG} (seed=${SEED}) HC pretrain"
  echo "=========================================="
  if [[ ! -f "$SDIR/HC/pretrain_best.pt" ]]; then
    python3 main.py --config "$CONFIG" --mode pretrain \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --seed "$SEED" --checkpoint_dir "$SDIR" --no_eval_after_train
  else
    echo "Skip HC pretrain (exists): $SDIR/HC/pretrain_best.pt"
  fi

  echo "=========================================="
  echo "[$(date '+%F %T')] START ${TAG} (seed=${SEED}) MDD finetune"
  echo "=========================================="
  if [[ ! -f "$SDIR/MDD/finetune_best.pt" ]]; then
    python3 main.py --config "$CONFIG" --mode finetune \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --seed "$SEED" --checkpoint_dir "$SDIR" \
      --pretrained_weight "$SDIR/HC/pretrain_best.pt" --no_eval_after_train
  else
    echo "Skip MDD finetune (exists): $SDIR/MDD/finetune_best.pt"
  fi

  echo "=========================================="
  echo "[$(date '+%F %T')] Compute own training reference for ${TAG}"
  echo "=========================================="
  local REF_JSON="$RDIR/说明/共享阻尼校准参考.json"
  local LEGACY_REF_JSON="$RDIR/说明/A-E3-Cal_校准参考.json"
  if [[ -f "$LEGACY_REF_JSON" && ! -f "$REF_JSON" ]]; then
    REF_JSON="$LEGACY_REF_JSON"
  fi
  if [[ ! -f "$REF_JSON" ]]; then
    python3 -m analysis.shared_damping_train_ref \
      --hc_ckpt "$SDIR/HC/pretrain_best.pt" \
      --mdd_ckpt "$SDIR/MDD/finetune_best.pt" \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --out_dir "$RDIR"
  else
    echo "Skip train-ref (exists): $REF_JSON"
  fi

  echo "=========================================="
  echo "[$(date '+%F %T')] Run test evaluation & Q1/Q2/Q3 check for ${TAG}"
  echo "=========================================="
  python3 -m analysis.multiseed_evaluation \
    --seed_tag "${TAG}" \
    --hc_ckpt "$SDIR/HC/pretrain_best.pt" \
    --mdd_ckpt "$SDIR/MDD/finetune_best.pt" \
    --cal_ref "$REF_JSON" \
    --data_root "$DATA_ROOT" --device "$DEVICE" \
    --out_dir "$OUT_BASE/中间产物"
}

run_seed "Seed-1" 2025
run_seed "Seed-2" 2026

echo "[$(date '+%F %T')] Running Seed-0 review & 3-seed aggregation"
python3 -m analysis.multiseed_evaluation \
  --seed_tag "Seed-0" \
  --hc_ckpt "checkpoints/NeuroTwin_V9/HC/pretrain_best.pt" \
  --mdd_ckpt "checkpoints/NeuroTwin_V9/MDD/finetune_best.pt" \
  --cal_ref "checkpoints/NeuroTwin_V9/calibration/shared_damping_reference.json" \
  --data_root "$DATA_ROOT" --device "$DEVICE" \
  --out_dir "$OUT_BASE/中间产物"

python3 -m analysis.multiseed_evaluation --aggregate \
  --inputs "$OUT_BASE/中间产物/Seed-0_复核汇总.json" \
           "$OUT_BASE/中间产物/Seed-1_复核汇总.json" \
           "$OUT_BASE/中间产物/Seed-2_复核汇总.json" \
  --out_dir "$OUT_BASE"

echo "[$(date '+%F %T')] ALL MULTI-SEED RUNS & AGGREGATION COMPLETE!"
