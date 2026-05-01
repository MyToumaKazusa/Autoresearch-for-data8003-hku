# DATA8003 — Sampling-Only Diffusion Optimization

Given a frozen EDM checkpoint on CIFAR-10, this project searches for the best sampler hyperparameters under two NFE (number of function evaluations) budgets. No model retraining or architecture changes are involved.

## What does the search agent do?

It loops through a propose → generate → evaluate → record cycle:

1. Pick a sampler config (solver, steps, discretization, schedule, noise, etc.)
2. Generate 5 000 images with that config
3. Compute FID against CIFAR-10 reference statistics
4. Feed the result back to decide what to try next

The agent starts with a curated portfolio of promising candidates, then switches to mutating the best config found so far. See `src/sampler_search/search_agent.py` for details.

## How well does it work?

**NFE <= 20** — Baseline Euler-20 gives FID 13.918. Best found: Heun-10 with stochastic noise 0.02 → FID **8.811** (37% better).

**NFE <= 50** — Baseline Heun-25 gives FID 7.767. Best found: Heun-24 with stochastic noise 0.1 → FID **7.424** (4.4% better).

Machine-readable results live in `results/report_ready_summary.csv` and `results/best_nfe{20,50}_sampler.json`.

## Quick start

**1. Environment**

```bash
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
# PyTorch — pick the right CUDA wheel for your machine:
./.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch
```

**2. External assets**

```bash
mkdir -p external artifacts/checkpoints artifacts/stats
git clone https://github.com/NVlabs/edm.git external/edm
wget -O artifacts/checkpoints/baseline-cifar10-32x32-uncond-vp.pkl \
  https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/baseline/baseline-cifar10-32x32-uncond-vp.pkl
wget -O artifacts/stats/cifar10_ref_stats.npz \
  https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz
./.venv/bin/python scripts/patch_edm.py --edm-path external/edm
```

**3. Run experiments**

```bash
# Baselines
./.venv/bin/python -m src.sampler_search.cli baseline --budget nfe20 --num-images 5000
./.venv/bin/python -m src.sampler_search.cli baseline --budget nfe50 --num-images 5000

# Automated search (20 trials each)
./.venv/bin/python -m src.sampler_search.cli search --budget nfe20 --trials 20 --num-images 5000
./.venv/bin/python -m src.sampler_search.cli search --budget nfe50 --trials 20 --num-images 5000

# Print summary table
./.venv/bin/python -m src.sampler_search.cli summarize
```

## Project structure

- `src/sampler_search/` — all custom code (agent, search space, EDM bridge, metrics, CLI)
- `configs/` — YAML files for budget-specific and default settings
- `logs/` — per-trial CSV and JSONL experiment logs
- `results/` — curated best configs and summary tables
- `scripts/` — one-time EDM compatibility patch
- `external/` — cloned EDM repo (git-ignored)
- `artifacts/` — downloaded checkpoint and FID stats (git-ignored)
