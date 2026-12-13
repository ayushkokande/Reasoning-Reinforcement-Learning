---
title: Math Reasoning with SFT and GRPO
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: 1.68.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Results browser for SFT and GRPO on Qwen2.5-Math-1.5B
---

# Results browser

Streamlit app over the experiment results: the zero-shot baseline, the SFT
size sweep, the GRPO learning-rate sweep and ablations, off-policy GRPO,
sampled responses, and a live checker for both reward functions.

Run it from the repo root:

```sh
python scripts/export_dashboard.py              # results/ -> dashboard/data/
uv run --with streamlit streamlit run dashboard/app.py
```

## Hugging Face Space

`scripts/build_space.sh` assembles a self-contained copy in `build/space/`
(this app, its data, and the reward code it needs). Upload that folder to a
Streamlit Space:

```sh
bash scripts/build_space.sh
hf upload <user>/<space> build/space . --repo-type space
```

This README's header is the Space configuration.
