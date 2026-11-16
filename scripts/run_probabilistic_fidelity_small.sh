#!/bin/bash
# 概率分段保真损失（治本路线）：小规模从头试点
# 单臂 概率保真：--probabilistic True --long_phase_primary False --probabilistic_fidelity True
#   长程 H17–32 去掉拉平中位数的 q50 pinball，改在中位数上加 P0-A 长程剖面的
#   谱/FC/差分/相关保真项（固定系数，无学习权重）；H1–16 三分位 pinball 保持，
#   端点 q10/q90 全 H32 保持以维持区间校准。不改 forward 混合逻辑。
# 与纯概率臂（长程概率预测_20261114）唯一差异就是损失口径 --probabilistic_fidelity，
#   数据/划分/轮数/batch/seed 全部一致，构成干净消融。
# 对照复用既有同划分小规模权重，不重训：
#   P0 点预测 = 长程P1半自回归_20261114/对照_{HC,MDD}
#   纯概率    = 长程概率预测_20261114/概率_{HC,MDD}
# out_proj 形状 [3,256] 无法热启动 P0，故从头训练；HC 从头 → MDD 从本臂 HC best 微调。
# 划分复用 P1-B 实验（逐位一致）。幂等：.完成 标记跳过；training_state.pt 自动续训。
# 用法（仓库根目录）：bash scripts/run_probabilistic_fidelity_small.sh
set -uo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-/home/user/anaconda3/envs/mamba/bin/python}
DEVICE=${DEVICE:-cuda:1}
DATA_ROOT=${DATA_ROOT:-/home/user/Neurotwin_data/AAL116_data/小规模数据_10pct}
EXP_ROOT=${EXP_ROOT:-results/模型优化/概率分段保真_20261116}
SPLITS_DIR=${SPLITS_DIR:-废弃方案与文件/results/模型优化/长程P1半自回归_20261114/划分}
EPOCHS=${EPOCHS:-150}
BATCH=${BATCH:-32}
EVAL_BATCH=${EVAL_BATCH:-128}
ARM=概率保真

mkdir -p "$EXP_ROOT"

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
  local -a extra=(--probabilistic True --long_phase_primary False --probabilistic_fidelity True)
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