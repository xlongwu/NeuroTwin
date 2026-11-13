#!/bin/bash
# 时间Token化变体 小规模验证流水线（时间Token化方案对比与选型.md 消融顺序）
# 臂：对照 / C(卷积编码) / B(多尺度) / BC(组合)；回退臂 AC / A 可显式传入。
# 每臂两阶段：HC 从头预训练 → MDD 从本臂 HC best 微调；150轮，GPU1。
# 幂等：阶段完成写 .完成 标记则跳过；有 training_state.pt 无标记则自动续训。
# 用法（仓库根目录）：bash scripts/run_patch_tokenization_small.sh [臂名...]
set -uo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-/home/user/anaconda3/envs/mamba/bin/python}
DEVICE=${DEVICE:-cuda:1}
DATA_ROOT=${DATA_ROOT:-/home/user/Neurotwin_data/AAL116_data/小规模数据_10pct}
EXP_ROOT=${EXP_ROOT:-results/模型优化/时间Token化_小规模验证_20261112}
EPOCHS=${EPOCHS:-150}
BATCH=${BATCH:-32}
EVAL_BATCH=${EVAL_BATCH:-128}

ARMS=("$@")
if [ ${#ARMS[@]} -eq 0 ]; then ARMS=(对照 C B BC); fi

for mode in pretrain finetune; do
  if [ ! -f "$EXP_ROOT/划分/subject_split_${mode}.json" ]; then
    echo "ERROR: 缺少划分文件 $EXP_ROOT/划分/subject_split_${mode}.json" >&2
    echo "请先运行: $PYTHON $EXP_ROOT/复现代码/生成划分.py" >&2
    exit 1
  fi
done

variant_flags() {
  case "$1" in
    对照) echo "" ;;
    C)  echo "--patch_encoder conv" ;;
    B)  echo "--patch_scheme multiscale" ;;
    BC) echo "--patch_scheme multiscale --patch_encoder conv" ;;
    AC) echo "--patch_stride 4 --patch_encoder conv" ;;
    A)  echo "--patch_stride 4" ;;
    *)  echo "未知实验臂: $1" >&2; return 1 ;;
  esac
}

run_stage() {  # $1=臂名 $2=mode(pretrain/finetune)
  local arm=$1 mode=$2 suffix name run_dir marker
  suffix=$([ "$mode" = pretrain ] && echo HC || echo MDD)
  name="${arm}_${suffix}"
  run_dir="$EXP_ROOT/$name"
  marker="$EXP_ROOT/.${name}.完成"
  if [ -f "$marker" ]; then echo "[skip] $name 已完成"; return 0; fi
  if [ -d "$run_dir" ] && [ ! -f "$run_dir/training_state.pt" ]; then
    echo "[FAILED] $name 目录已存在但无训练状态（首轮未完成？）：$run_dir" >&2
    echo "         请人工检查后清理该目录再重跑，避免 main.py 自动加序号另开目录。" >&2
    return 1
  fi
  local flags_text
  flags_text=$(variant_flags "$arm") || return 1
  local -a vf
  read -ra vf <<< "$flags_text"
  local -a extra=()
  if [ "$mode" = pretrain ]; then
    extra+=(--from_scratch)
  else
    local hc_best="$EXP_ROOT/${arm}_HC/base_best.pt"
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
      --split_file "$EXP_ROOT/划分/subject_split_${mode}.json" \
      --train_epochs "$EPOCHS" \
      --batch_size "$BATCH" \
      --eval_batch_size "$EVAL_BATCH" \
      --device "$DEVICE" \
      --checkpoint_dir "$EXP_ROOT" \
      --name "$name" \
      --save_training_state \
      --no_eval_after_train \
      "${extra[@]}" "${vf[@]}" \
      2>&1 | tee -a "$EXP_ROOT/${name}训练.log"; then
    touch "$marker"
    echo "=== [$(date '+%F %T')] 完成 $name ==="
  else
    echo "[FAILED] $name 训练失败（详见 $EXP_ROOT/${name}训练.log）" >&2
    return 1
  fi
}

FAIL=0
for arm in "${ARMS[@]}"; do
  run_stage "$arm" pretrain || FAIL=$((FAIL+1))
  run_stage "$arm" finetune || FAIL=$((FAIL+1))
done

echo "=== [$(date '+%F %T')] 流水线结束，失败阶段数: $FAIL ==="
for arm in "${ARMS[@]}"; do
  for suffix in HC MDD; do
    if [ -f "$EXP_ROOT/.${arm}_${suffix}.完成" ]; then
      echo "  [完成] ${arm}_${suffix}"
    else
      echo "  [未完成] ${arm}_${suffix}"
    fi
  done
done
exit "$FAIL"