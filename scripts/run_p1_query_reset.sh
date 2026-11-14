#!/bin/bash
# 长程 P1-A 查询增强实验流水线（长程预测逐项优化方案.md P1-A）
# 从 P0_HC best 热启动，加载后重置 query_scales=1.0（保持可训练），带 P0 三开关续训。
# 两阶段：HC 预训练（带 reset）→ MDD 从 P1_HC best 微调（不带 reset，继承适应后的 scales）。
# 对照=现有 P0_HC/P0_MDD best（不重训）。150 轮，batch 64，GPU1。
# 幂等：阶段完成写 .完成 标记则跳过；有 training_state.pt 无标记则自动续训（续训不重复 reset）。
# 用法（仓库根目录）：bash scripts/run_p1_query_reset.sh
# 冒烟：EXP_ROOT=/tmp/p1_smoke EPOCHS=1 bash scripts/run_p1_query_reset.sh
set -uo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-/home/user/anaconda3/envs/mamba/bin/python}
DEVICE=${DEVICE:-cuda:1}
DATA_ROOT=${DATA_ROOT:-/home/user/Neurotwin_data}
EXP_ROOT=${EXP_ROOT:-results/模型优化/长程P1查询增强_20261113}
EPOCHS=${EPOCHS:-150}
BATCH=${BATCH:-64}
EVAL_BATCH=${EVAL_BATCH:-128}
INIT_WEIGHT=${INIT_WEIGHT:-results/模型优化/长程P0分段损失与主路径_20261113/P0_HC/base_best.pt}
QUERY_RESET=${QUERY_RESET:-1.0}

P0_FLAGS=(--loss_segmented True --long_phase_primary True --selection_protocol staged)

mkdir -p "$EXP_ROOT"/{表格,图片,说明,复现代码}

if [ ! -f "$INIT_WEIGHT" ]; then
  echo "ERROR: 热启动权重不存在: $INIT_WEIGHT" >&2
  exit 1
fi

run_stage() {  # $1=mode(pretrain/finetune)
  local mode=$1 suffix name run_dir marker
  suffix=$([ "$mode" = pretrain ] && echo HC || echo MDD)
  name="P1_${suffix}"
  run_dir="$EXP_ROOT/$name"
  marker="$EXP_ROOT/.${name}.完成"
  if [ -f "$marker" ]; then echo "[skip] $name 已完成"; return 0; fi
  if [ -d "$run_dir" ] && [ ! -f "$run_dir/training_state.pt" ]; then
    echo "[FAILED] $name 目录已存在但无训练状态（首轮未完成？）：$run_dir" >&2
    echo "         请人工检查后清理该目录再重跑，避免 main.py 自动加序号另开目录。" >&2
    return 1
  fi
  local -a extra=()
  if [ "$mode" = pretrain ]; then
    extra+=(--init_weight "$INIT_WEIGHT" --query_scales_reset "$QUERY_RESET")
  else
    local hc_best="$EXP_ROOT/P1_HC/base_best.pt"
    if [ ! -f "$hc_best" ]; then
      echo "[FAILED] $name 缺少 P1_HC 权重: $hc_best" >&2
      return 1
    fi
    extra+=(--pretrained_weight "$hc_best")
  fi
  if [ -f "$run_dir/training_state.pt" ]; then
    echo "[resume] $name 从 $run_dir/training_state.pt 续训"
    extra+=(--resume_training_state "$run_dir/training_state.pt")
  fi
  echo "=== [$(date '+%F %T')] 开始 $name (mode=$mode, epochs=$EPOCHS, batch=$BATCH, device=$DEVICE) ==="
  if $PYTHON main.py \
      --mode "$mode" \
      --data_root "$DATA_ROOT" \
      --train_epochs "$EPOCHS" \
      --batch_size "$BATCH" \
      --eval_batch_size "$EVAL_BATCH" \
      --device "$DEVICE" \
      --checkpoint_dir "$EXP_ROOT" \
      --name "$name" \
      --save_training_state \
      --no_eval_after_train \
      "${P0_FLAGS[@]}" "${extra[@]}" \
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
if [ "$FAIL" -eq 0 ]; then
  run_stage finetune || FAIL=$((FAIL+1))
fi

echo "=== [$(date '+%F %T')] 流水线结束，失败阶段数: $FAIL ==="
for suffix in HC MDD; do
  if [ -f "$EXP_ROOT/.P1_${suffix}.完成" ]; then
    echo "  [完成] P1_${suffix}"
  else
    echo "  [未完成] P1_${suffix}"
  fi
done
exit "$FAIL"