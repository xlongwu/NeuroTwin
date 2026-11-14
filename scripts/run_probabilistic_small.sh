#!/bin/bash
# 概率预测（分位数回归）小规模从头试点（长程预测逐项优化方案.md 方向B）
# 单臂 概率：--probabilistic True --long_phase_primary False（关闭主路径混合，
#   避免 alpha(h) 压缩长程区间造成"区间随时距增宽"假阴性）。
# out_proj 形状变化无法热启动正式 P0，故从头训练；点参照复用 P1-B 对照（注明混淆）。
# 两阶段：HC 从头预训练 → MDD 从本臂 HC best 微调；150轮，GPU1。
# 划分复用 P1-B 实验（逐位一致）。幂等：.完成 标记跳过；training_state.pt 自动续训。
# 用法（仓库根目录）：bash scripts/run_probabilistic_small.sh
set -uo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-/home/user/anaconda3/envs/mamba/bin/python}
DEVICE=${DEVICE:-cuda:1}
DATA_ROOT=${DATA_ROOT:-/home/user/Neurotwin_data/AAL116_data/小规模数据_10pct}
EXP_ROOT=${EXP_ROOT:-results/模型优化/长程概率预测_20261114}
SPLITS_DIR=${SPLITS_DIR:-results/模型优化/长程P1半自回归_20261114/划分}
EPOCHS=${EPOCHS:-150}
BATCH=${BATCH:-32}
EVAL_BATCH=${EVAL_BATCH:-128}
ARM=概率

for mode in pretrain finetune; do
  if [ ! -f "$SPLITS_DIR/subject_split_${mode}.json" ]; then
    echo "ERROR: 缺少划分文件 $SPLITS_DIR/subject_split_${mode}.json（复用 P1-B 划分）" >&2
    exit 1
  fi
done

run_stage() {  # $1=mode(pretrain/finetune)
  local mode=$1 suffix name run_dir marker
  suffix=$([ "$mode" = pretrain ] && echo HC || echo MDD)
  name="${ARM}_${suffix}"
  run_dir="$EXP_ROOT/$name"
  marker="$EXP_ROOT/.${name}.完成"
  if [ -f "$marker" ]; then echo "[skip] $name 已完成"; return 0; fi
  if [ -d "$run_dir" ] && [ ! -f "$run_dir/training_state.pt" ]; then
    echo "[FAILED] $name 目录已存在但无训练状态：$run_dir（请人工检查后清理再重跑）" >&2
    return 1
  fi
  local -a extra=(--probabilistic True --long_phase_primary False)
  if [ "$mode" = pretrain ]; then
    extra+=(--from_scratch)
  else
    local hc_best="$EXP_ROOT/${ARM}_HC/base_best.pt"
    if [ ! -f "$hc_best" ]; then
      echo "[FAILED] $name 缺少本臂 HC 权重: $hc_best" >&2
      return 1
    fi
    extra+=(--pretrained_weight "$hc_best")
  fi
  if [ -f "$run_dir/training_state.pt" ]; then
    echo "[resume] $name 从 $run_dir/training_state.pt 续训"
    extra+=(--resume_training_state "$run_dir/training_state.pt")
  fi
  echo "=== [$(date '+%F %T')] 开始 $name (mode=$mode, epochs=$EPOCHS, device=$DEVICE) ==="
  if $PYTHON main.py \
      --mode "$mode" \
      --data_root "$DATA_ROOT" \
      --split_file "$SPLITS_DIR/subject_split_${mode}.json" \
      --train_epochs "$EPOCHS" \
      --batch_size "$BATCH" \
      --eval_batch_size "$EVAL_BATCH" \
      --device "$DEVICE" \
      --checkpoint_dir "$EXP_ROOT" \
      --name "$name" \
      --save_training_state \
      --no_eval_after_train \
      "${extra[@]}" \
      2>&1 | tee -a "$EXP_ROOT/${name}训练.log"; then
    touch "$marker"
    echo "=== [$(date '+%F %T')] 完成 $name ==="
  else
    echo "[FAILED] $name 训练失败（详见 $EXP_ROOT/${name}训练.log）" >&2
    return 1
  fi
}

FAIL=0
run_stage pretrain || FAIL=$((FAIL+1))
run_stage finetune || FAIL=$((FAIL+1))
echo "=== [$(date '+%F %T')] 流水线结束，失败阶段数: $FAIL ==="
for suffix in HC MDD; do
  if [ -f "$EXP_ROOT/.${ARM}_${suffix}.完成" ]; then echo "  [完成] ${ARM}_${suffix}"; else echo "  [未完成] ${ARM}_${suffix}"; fi
done
exit "$FAIL"