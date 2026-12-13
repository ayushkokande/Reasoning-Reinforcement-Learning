#!/bin/bash
# Every experiment, queued on one GPU (policy and vLLM share cuda:0):
# zero-shot baseline -> SFT size sweep (+ test evals) -> GRPO learning-rate sweep
# -> GRPO ablations (baseline, length norm, std norm), each starting from the
# previous winner -> off-policy GRPO.
#
# Each run writes results/<run>/{cmd.txt,log.txt,...}; checkpoints go to
# checkpoints/<run>. A run with results/<run>/DONE is skipped, so rerunning this
# script resumes the queue. Progress: results/status.tsv.
#
#   tmux new -d -s a3 'WANDB_BASE_URL=... WANDB_ENTITY=... bash scripts/run_all.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
: "${WANDB_BASE_URL:?set WANDB_BASE_URL}"
mkdir -p results checkpoints

status() { printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" | tee -a results/status.tsv; }

run() {  # run NAME CMD...
    local name=$1; shift
    local dir="results/$name"
    if [ -f "$dir/DONE" ]; then status "$name" skip; return 0; fi
    mkdir -p "$dir"
    printf '%q ' "$@" > "$dir/cmd.txt"; echo >> "$dir/cmd.txt"
    status "$name" start
    "$@" > "$dir/log.txt" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then touch "$dir/DONE"; status "$name" done; else status "$name" "FAILED rc=$rc"; fi
    return $rc
}

evaluate() {  # evaluate NAME MODEL [extra args]
    local name=$1 model=$2; shift 2
    run "$name" "$PY" -m reasoning_rl.evaluate --model "$model" \
        --results-json "results/$name/test.json" "$@"
}

# zero-shot baseline
evaluate baseline_math Qwen/Qwen2.5-Math-1.5B --math-baseline \
    --log-jsonl results/baseline_math/generations.jsonl
evaluate baseline_test Qwen/Qwen2.5-Math-1.5B
status phase:baseline finished

# SFT: training-set size sweep
SFT=("$PY" -m reasoning_rl.train_sft --train-data-path data/intellect_math/train
     --learning-rate 5e-5 --per-device-batch-size 1 --gradient-accumulation-steps 2
     --max-grad-norm 1.0 --device cuda:0 --vllm-device cuda:0 --vllm-gpu-mem 0.3
     --math-eval-n 128 --eval-max-new-tokens 2048 --wandb-project a3-sft)
sft() {  # sft NAME EPOCHS EVAL_EVERY [extra args]
    local name=$1 epochs=$2 every=$3; shift 3
    run "$name" "${SFT[@]}" --num-epochs "$epochs" --eval-every "$every" \
        --output-dir "checkpoints/$name" --results-dir "results/$name" --wandb-run-name "$name" "$@" \
        && evaluate "${name}_test" "checkpoints/$name"
}
sft sft_n128 4 10 --max-train-samples 128
sft sft_n256 4 20 --max-train-samples 256
sft sft_n512 4 40 --max-train-samples 512
sft sft_n1024 4 80 --max-train-samples 1024
sft sft_full 1 200
status phase:sft finished

# GRPO on Countdown
GRPO=("$PY" -m reasoning_rl.train_grpo --model-id Qwen/Qwen2.5-Math-1.5B-Instruct
      --countdown-dataset data/countdown/dataset --n-grpo-steps 200
      --rollout-batch-size 16 --group-size 8 --train-batch-size 16 --gradient-accumulation-steps 4
      --sampling-temperature 0.7 --sampling-min-tokens 4 --sampling-max-tokens 1024
      --advantage-eps 1e-6 --device cuda:0 --vllm-device cuda:0 --gpu-memory-utilization 0.3
      --eval-every 10 --eval-n 512 --test-n 1024 --wandb-project a3-grpo)
grpo() {  # grpo NAME [args]
    local name=$1; shift
    run "$name" "${GRPO[@]}" --output-dir "checkpoints/$name" --results-dir "results/$name" \
        --wandb-run-name "$name" "$@"
}
pick() {  # pick [--field F] RUN... -> winner (run name or config field); scores to selections.log
    "$PY" scripts/select_best.py "$@" 2>> results/selections.log
}
stop() { status grpo "stopped: $1"; exit 1; }
redo_if_changed() {  # redo_if_changed RUN FIELD=VALUE...: set aside a finished run picked under other winners
    local name=$1 kv; shift
    [ -f "results/$name/DONE" ] || return 0
    for kv in "$@"; do
        if [ "$(pick --field "${kv%%=*}" "$name")" != "${kv#*=}" ]; then
            mkdir -p results/superseded && mv "results/$name" "results/superseded/${name}_$(date +%s)"
            status "$name" "superseded: rerun with $kv"
            return 0
        fi
    done
}

grpo grpo_lr1e-5 --learning-rate 1e-5
grpo grpo_lr3e-5 --learning-rate 3e-5
grpo grpo_lr3e-6 --learning-rate 3e-6
LR_RUN=$(pick grpo_lr1e-5 grpo_lr3e-5 grpo_lr3e-6) || stop "no finished LR run"
LR=$(pick --field learning_rate "$LR_RUN") || stop "cannot read $LR_RUN config"
status phase:grpo_lr "finished; best=$LR_RUN lr=$LR"

grpo grpo_no_baseline --learning-rate "$LR" --loss-type no_baseline
LOSS_RUN=$(pick "$LR_RUN" grpo_no_baseline) || stop "no finished loss-type run"
LOSS=$(pick --field loss_type "$LOSS_RUN") || stop "cannot read $LOSS_RUN config"
status phase:grpo_baseline "finished; best=$LOSS_RUN loss=$LOSS"

grpo grpo_masked_normalize --learning-rate "$LR" --loss-type "$LOSS" --length-normalization masked_normalize
NORM_RUN=$(pick "$LOSS_RUN" grpo_masked_normalize) || stop "no finished length-norm run"
NORM=$(pick --field length_normalization "$NORM_RUN") || stop "cannot read $NORM_RUN config"
status phase:grpo_length_norm "finished; best=$NORM_RUN norm=$NORM"

if [ "$LOSS" = no_baseline ]; then
    status grpo_no_std "note: no_baseline uses raw rewards, so std norm has no effect"
fi
redo_if_changed grpo_no_std "learning_rate=$LR" "loss_type=$LOSS" "length_normalization=$NORM"
grpo grpo_no_std --learning-rate "$LR" --loss-type "$LOSS" --length-normalization "$NORM" --no-std-normalization
STD_RUN=$(pick "$NORM_RUN" grpo_no_std) || stop "no finished std-norm run"
STD=$(pick --field use_std_normalization "$STD_RUN") || stop "cannot read $STD_RUN config"
status phase:grpo_std_norm "finished; best=$STD_RUN"

# Off-policy GRPO (optional part): several GRPO-Clip steps per rollout batch,
# otherwise the best settings so far. On-policy GRPO-Clip has the same gradient
# as reinforce_with_baseline, so $STD_RUN is the comparison point.
OFF=(--learning-rate "$LR" --loss-type grpo_clip --length-normalization "$NORM")
[ "$STD" = False ] && OFF+=(--no-std-normalization)
for r in grpo_offpolicy_e2 grpo_offpolicy_e4 grpo_offpolicy_e2_tb8; do
    redo_if_changed "$r" "learning_rate=$LR" "length_normalization=$NORM" "use_std_normalization=$STD"
done
grpo grpo_offpolicy_e2 "${OFF[@]}" --epochs-per-rollout-batch 2
grpo grpo_offpolicy_e4 "${OFF[@]}" --epochs-per-rollout-batch 4
grpo grpo_offpolicy_e2_tb8 "${OFF[@]}" --epochs-per-rollout-batch 2 --train-batch-size 8
status phase:grpo_off_policy finished
status queue "all done"
