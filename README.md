# StudentProbe

Code and results for **StudentProbe: What Survives Distillation in Training-Free Video Diffusion Acceleration** (Runguo Li\*, Zhixuan Liang, Xuhan Sheng, Hongye Yang, Dezhen Lu, Chuangqi Li, Fei Shen, Chuang Yang, Xiaoshuai Hao, Li Zhang; \* corresponding author). Affiliations as in the arXiv preprint: University of Illinois at Urbana-Champaign; Hong Kong Polytechnic University; Institute of Science Tokyo; Georgia Institute of Technology; Eberhard-Karls-Universität Tübingen; Utrecht University; National University of Singapore; Xiaomi Corporation.

> Public release. The commands below were run on a copy of this repository on the authors' cluster; a run from a fresh clone is still pending.

## Contents

- `gmsa/`: the package (samplers, accelerators, selectors, measurement code, analysis scripts)
- `vendor/`: vendored model code with its licence files (see `THIRD_PARTY.md`)
- `prompts/`: the prompt sets used in the paper
- `results/summaries/`: the summary tables cited by the paper
- `tests/`: unit and equivalence tests
- `docs/reproduce.md`: the reproduction matrix (per paper table and figure)

## Setup

Python 3.11 is required (`requires-python` in `pyproject.toml`). Dependencies are locked in `uv.lock`.

```bash
uv sync --frozen
```

External checkouts (for some baselines) are located through the `GMSA_EXT` environment variable. Models are downloaded from Hugging Face into `HF_HUB_CACHE`.

## Tests

```bash
uv run --frozen python -m pytest -q   # not yet run from a clean clone
```

## Licence

MIT (see `LICENSE`). Third-party code keeps its own licence (see `THIRD_PARTY.md`). Model weights and datasets are not redistributed.

## Citation

See `CITATION.cff`.
