- **SFT helps, but data size barely matters here.** Every subset from 128 to
  1024 examples beats zero-shot MATH (0.608) by 6 to 10 points, and the gaps
  between them are within noise. One epoch over all 10k examples is the weakest
  run (0.628).
- **GRPO learning rate.** 1e-5 climbs steadily to 0.50 validation reward. 3e-6
  is too slow, and 3e-5 is fast but unstable.
- **Ablations.** The group-mean baseline is worth about 5 test points.
  `masked_normalize` stalls and makes responses longer. Turning off std
  normalization is close to a tie on reward but lowers the format rate.
- **Off-policy.** Two GRPO-Clip epochs per rollout batch is the best run
  (0.513 test, against 0.446 on-policy). Four epochs collapses around step 125,
  when the clip fraction jumps, and afterwards some prompts get long runs of one
  repeated word.
- **One seed per setting.** With 1024 test prompts the standard error is about
  1.5 points, so read small gaps with care.
- **vLLM prefix caching is off.** With it on, `load_weights` left stale
  attention keys and values for the repeated validation prompts, and validation
  curves stopped matching the weights. Every run shown here had it off.
