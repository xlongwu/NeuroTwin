#!/bin/bash
# [已废弃 2026-11-13] GatedDeltaNet 全量对照收益不明显，Block 已回退为 CausalTemporalAttention。
# 本脚本名不副实（--from_scratch 现在训练的是原架构），仅作历史保留；
# 当前长程优化实验见 scripts/run_p0_long_horizon.sh。
# GatedDeltaNet 完整预训练 + 微调流水线
# batch_size=32（原64在GatedDeltaNet下OOM），其余超参沿用 configs/neurotwin.json
set -euo pipefail

PYTHON=/home/user/anaconda3/envs/mamba/bin/python
DATA_ROOT=/home/user/Neurotwin_data
CKPT_DIR=checkpoints/GatedDeltaNet_1111
LOG_DIR=logs/GatedDeltaNet_1111
mkdir -p "$LOG_DIR"

echo "=== [$(date)] 阶段1: HC 预训练 (from_scratch) ==="
$PYTHON main.py \
  --mode pretrain \
  --from_scratch \
  --data_root "$DATA_ROOT" \
  --checkpoint_dir "$CKPT_DIR" \
  --batch_size 32 \
  --eval_batch_size 128 \
  --device cuda:0 \
  --save_training_state \
  --no_eval_after_train \
  2>&1 | tee "$LOG_DIR/pretrain.log"

PRETRAIN_BEST="$CKPT_DIR/neurotwin_pretrain/base_best.pt"
if [ ! -f "$PRETRAIN_BEST" ]; then
  echo "ERROR: 预训练最佳权重不存在: $PRETRAIN_BEST"
  exit 1
fi

echo "=== [$(date)] 阶段2: MDD 条件微调 ==="
$PYTHON main.py \
  --mode finetune \
  --data_root "$DATA_ROOT" \
  --checkpoint_dir "$CKPT_DIR" \
  --pretrained_weight "$PRETRAIN_BEST" \
  --batch_size 32 \
  --eval_batch_size 128 \
  --device cuda:0 \
  --save_training_state \
  --no_eval_after_train \
  2>&1 | tee "$LOG_DIR/finetune.log"

echo "=== [$(date)] 全部完成 ==="
echo "预训练权重: $PRETRAIN_BEST"
echo "微调权重: $CKPT_DIR/neurotwin_finetune/finetuned_best.pt"