# Math reasoning with SFT and GRPO

Fine-tuning Qwen2.5-Math-1.5B to reason, in three steps:

1. **Baseline.** Zero-shot accuracy of `Qwen/Qwen2.5-Math-1.5B` on MATH and on
   the Intellect test split, graded by answer equivalence.
2. **SFT.** Supervised fine-tuning on Intellect math reasoning traces, sweeping
   the training-set size from 128 examples to 10k.
3. **GRPO.** Reinforcement learning on Countdown (reach a target number with
   `+ - * /`, using each given number once), starting from
   `Qwen/Qwen2.5-Math-1.5B-Instruct`. A learning-rate sweep, three ablations
   (reward baseline, length normalization, std normalization), and off-policy
   updates with several GRPO-Clip steps per rollout batch.

Scaffolding and tests are adapted from [Stanford CS336](https://github.com/stanford-cs336/);
credit to the course staff for the original materials.

## Layout

```
reasoning_rl/
  data.py          prompts; MATH, Intellect and Countdown loaders; SFT dataset and padding
  policy.py        tokenizing (prompt, response) pairs, response log-probs, entropy, masked reductions
  objectives.py    SFT loss, group-normalized advantages, policy-gradient losses
  rewards.py       Countdown reward; math answer equivalence via math_grader.py
  math_grader.py   from sail-sg/understand-r1-zero (Apache 2.0)
  train_sft.py     SFT with periodic MATH evaluation
  train_grpo.py    GRPO: vLLM rollouts, rewards, on- or off-policy updates, evaluation
  evaluate.py      greedy MATH / Intellect evaluation of a model or checkpoint
  vllm_engine.py   vLLM engine on the training GPU, synced with the policy
  tracking.py      wandb plus per-run CSV / JSON files
  prompts/
scripts/
  setup.sh         build the GPU environment and unpack the data
  run_all.sh       queue every experiment on one GPU, resumable
  select_best.py   pick the best GRPO run of a sweep
  plot_results.py  figures and tables from results/
  export_dashboard.py  results/ -> dashboard/data/
  results_io.py    readers for results/, shared by the scripts above
  build_space.sh   assemble the Hugging Face Space
dashboard/         Streamlit app over the results (Hugging Face Space)
tests/
```

## Setup

The default `pyproject.toml` has no vLLM, so it installs anywhere and is
enough for the unit tests:

```sh
uv sync
uv run pytest
```

Training needs a CUDA GPU and vLLM 0.7.2. `vllm_engine.py` patches the V0
engine, and vLLM 0.7.2 pins torch 2.5.1. Those pins live in `pyproject-gpu.toml` and
`uv-gpu.lock`, which `scripts/setup.sh` installs:

```sh
bash scripts/setup.sh path/to/data.tgz   # unpacks to data/countdown, data/intellect_math
```

The venv goes to `FAST_DIR` (default `~/.cache/reasoning-rl`), so it can sit on
local disk while the repo stays on a network volume.

## Running

Everything runs on a single 80 GB GPU. vLLM shares the GPU with the policy
and takes 30% of its memory:

```sh
export WANDB_BASE_URL=...   # only for a self-hosted wandb server
tmux new -d -s runs 'bash scripts/run_all.sh'
```

Each run writes `results/<run>/` with `cmd.txt`, `log.txt`, `config.json`,
`metrics.csv` (`step,key,value`) and, for GRPO, `rollouts.jsonl` (sampled
responses) and `test.json`. Checkpoints go to `checkpoints/<run>/`. Progress is
appended to `results/status.tsv`. Rerunning the script skips runs that
finished. The GRPO ablations start from whichever setting won the previous
comparison, by mean validation reward over the last three evaluations.

```sh
uv run --extra train python scripts/plot_results.py  # figures/ + Markdown tables
python scripts/export_dashboard.py                   # dashboard/data/ for the Streamlit app
uv run --with streamlit streamlit run dashboard/app.py
```

`dashboard/` is also a Hugging Face Space: `bash scripts/build_space.sh` builds a
self-contained copy in `build/space/` (see `dashboard/README.md`).

Single runs:

```sh
python -m reasoning_rl.evaluate --model Qwen/Qwen2.5-Math-1.5B
python -m reasoning_rl.train_sft --max-train-samples 512 --num-epochs 4 --vllm-device cuda:0 --vllm-gpu-mem 0.3
python -m reasoning_rl.train_grpo --vllm-device cuda:0 --gpu-memory-utilization 0.3
```

## Results

One run per setting (seed 42) on a single A100 80GB in bf16. The tables are
printed by `scripts/plot_results.py` from `results/` (gitignored);
`dashboard/data/results.json` is a smaller export of the same runs.

### Baseline and SFT

Greedy decoding on 500 problems from each test set, graded by answer
equivalence.

| Model | MATH test | Intellect test |
|---|---|---|
| Qwen2.5-Math-1.5B, zero-shot | 0.608 | 0.636 |
| SFT, 128 examples | **0.712** | 0.676 |
| SFT, 256 examples | 0.678 | **0.688** |
| SFT, 512 examples | 0.666 | 0.646 |
| SFT, 1024 examples | 0.692 | 0.676 |
| SFT, 10k examples (1 epoch) | 0.628 | 0.614 |

Of the 500 zero-shot MATH answers, 304 are correct, 166 are well formed but
wrong, and 30 have no answer the grader can parse.

The subsets train for 4 epochs at lr 5e-5 with batch size 2. All four beat
zero-shot on MATH by 6 to 10 points, but they are close to each other: with 500
problems the standard error is about 2 points, so the order among 128 to 1024
examples is mostly noise. One epoch over all 10k examples (5,000 optimizer
steps at the same learning rate) is the weakest run. Its validation accuracy
drops in the first half epoch and doesn't recover. With one seed I can't tell
whether that comes from the data or from a learning rate that is too high for
a run that long.

![SFT loss and validation accuracy](figures/sft_curves.png)

Validation uses 128 problems from the MATH train split (SFT trains on
Intellect only), so a single evaluation moves by about 4 points. Read the
trend, not individual points.

### GRPO on Countdown

`Qwen2.5-Math-1.5B-Instruct`, 200 steps. Each step samples 8 responses for each
of 2 prompts (temperature 0.7, at most 1024 tokens) and takes one optimizer
step on them. AdamW, betas (0.9, 0.95), no weight decay. The reward is 1 when
the `<answer>` block reaches the target using every number once. The format
reward (the answer parses as an equation or as steps) is logged but not
trained on. Validation is 512 dev prompts every 10 steps, test is 1024 test
prompts with the final weights, both greedy.

The Instruct model starts at 0.104 validation reward. Only 17% of its first
answers are well formed; most put the result in `\boxed{}` with no answer tags.
The course's reference implementation reaches about 0.37 with the same
defaults.

| Run | LR | Loss | Length norm | Std norm | Steps / batch | Best val | Val, last 3 | Test (1024) | Test format |
|---|---|---|---|---|---|---|---|---|---|
| grpo_lr3e-6 | 3e-6 | reinforce_with_baseline | masked_mean | yes | 1 | 0.324 | 0.304 | 0.270 | 0.619 |
| **grpo_lr1e-5** | 1e-5 | reinforce_with_baseline | masked_mean | yes | 1 | 0.502 | **0.500** | 0.446 | 0.682 |
| grpo_lr3e-5 | 3e-5 | reinforce_with_baseline | masked_mean | yes | 1 | 0.510 | 0.418 | 0.388 | 0.418 |
| grpo_no_baseline | 1e-5 | no_baseline | masked_mean | yes | 1 | 0.475 | 0.457 | 0.395 | 0.699 |
| grpo_masked_normalize | 1e-5 | reinforce_with_baseline | masked_normalize | yes | 1 | 0.406 | 0.342 | 0.292 | 0.424 |
| grpo_no_std | 1e-5 | reinforce_with_baseline | masked_mean | no | 1 | 0.486 | 0.477 | 0.442 | 0.572 |
| **grpo_offpolicy_e2** | 1e-5 | grpo_clip | masked_mean | yes | 2 | 0.566 | **0.559** | **0.513** | 0.592 |
| grpo_offpolicy_e2_tb8 | 1e-5 | grpo_clip | masked_mean | yes | 4 | 0.467 | 0.439 | 0.412 | 0.757 |
| grpo_offpolicy_e4 | 1e-5 | grpo_clip | masked_mean | yes | 4 | 0.510 | 0.195 | 0.190 | 0.345 |

The comparisons run in order, and each starts from the winner of the previous
one, picked by mean validation reward over the last three evaluations
("Val, last 3"). The same setting won every time: lr 1e-5, a baseline,
`masked_mean`, std normalization on. With 1024 test prompts the standard error
is about 1.5 points.

**Learning rate.** 3e-6 learns slowly and is still rising at step 200. 3e-5
climbs fastest at first but doesn't settle: validation reward swings between
0.33 and 0.51, and only 42% of its test answers are well formed.

![GRPO learning-rate sweep](figures/grpo_lr_sweep.png)

**Baseline.** Subtracting the group mean is worth about 5 points on test (0.446
against 0.395) at a similar format rate. Without it the advantage is the raw
0/1 reward, so correct answers get pushed up but wrong ones are never pushed
down.

**Length normalization.** `masked_normalize` divides each response's summed
loss by a fixed constant instead of its own length, so long responses carry
more gradient. Validation reward stalls near 0.35 after step 80, responses grow
from about 500 to 650 tokens, and test reward is 0.292.

**Std normalization.** Close to a tie: 0.442 against 0.446 on test, within
noise. Without it, fewer answers are well formed (0.572 against 0.682) and
responses run longer. Std normalization stays on.

![GRPO ablations](figures/grpo_ablations.png)

**Off-policy updates.** GRPO-Clip (clip range 0.2) makes it safe to take more
than one optimizer step per rollout batch. All three runs below start from the
final on-policy setting:

- 2 epochs over each batch of 16 (2 steps per batch) is the best run overall:
  0.513 on test, 7 points above on-policy, for about 15% more wall time (38.5
  minutes against 33). Under 0.1% of tokens get clipped.
- 2 epochs with batches of 8 (4 steps per batch) is ahead of on-policy for the
  first 70 steps but ends at 0.412. It has the highest format rate of any run (0.757).
- 4 epochs (4 steps per batch) is ahead at step 50 (0.510), then collapses
  around step 125, when the clip fraction jumps from 0.3% to about 1.7%, and later to
  5-6%. Afterwards some prompts get 1024 tokens of one repeated word ("near
  near near ...") while easy ones are still solved. Test reward is 0.190.

![Off-policy GRPO](figures/grpo_off_policy.png)

### vLLM prefix caching

A first pass of these experiments ran with vLLM's prefix caching on.
`load_weights` doesn't clear that cache, so the fixed validation prompts kept
reusing attention keys and values computed by older weights, and the
validation curves were wrong. It showed when a 3e-5 run reported 0.39
validation reward while its final weights scored 0 on test. In that pass,
rollouts also reused cached prompt prefixes, so training was slightly
off-policy. That 3e-5 run collapsed, and the clean rerun above didn't. With one
seed per run I can't say whether the cache caused the collapse. Caching is now
off (`reasoning_rl/vllm_engine.py`), and every number in this README comes from
runs with it off.
