# CMPE 258 HW2: Tokenizers and pre-training on web text (Parts 1–2)

Report: `CMPE_258_HW2_Report.pdf` (repo: https://github.com/AaronChandler976/CMPE_258_HW2). Everything else in this repo supports it. No checkpoints or datasets are included.

| Folder | Contents |
|---|---|
| `configs/` | Every config used, in the same layout as `nanolm/configs`, so the sweep files' relative `base:` paths resolve. My own files are `sweeps/hw2_tokenizers.yaml`, `sweeps/hw2_recipe.yaml`, `sweeps/hw2_scaling.yaml` and `sweeps/hw2_tokens2x.yaml`. |
| `results/<experiment>/summary.csv`, `summary.md` | Written by `python -m nanolm.analyze`: per-run metrics, mean ± std over seeds, and a paired test |
| `results/<experiment>/runs/<run>/` | Each run's `metrics.json`, `meta.json`, `config.yaml` and the train/eval curves (paths shortened) |
| `results/results_tables.md` | Every table in the report, generated from the run records |
| `figures/` | All figures in the report |
| `report/report.html` | Source of the report PDF |
| `scripts/` | `make_figures.py` (report figures), `results_tables.py` (tables and paired differences), `run_all.sh` (re-runs everything) |
| `requirements.txt` | Python packages |

## Experiments

| Part | Sweep | Runs | What it does |
|---|---|---:|---|
| 1. Tokenizers | `hw2_tokenizers.yaml` | 11 | 6 tokenizers on Tiny Shakespeare (L3 model, 16.4M tokens each); word-8192 plus two fixes (750-step schedule, dropout 0.3) with 2 seeds |
| 2. Recipe | `hw2_recipe.yaml` | 12 | Textbook GPT → + RMSNorm/RoPE → + WSD → + Muon at L4q size on FineWeb (16.4M tokens), plus the Muon + cosine control and a RoPE-only diagnostic, 2 seeds each |
| 3. Scaling | `hw2_scaling.yaml` | 5 | 128×2 to 384×6 at a fixed 8.2M tokens |
| 3. Scaling | `hw2_tokens2x.yaml` | 1 | 256×4 on 2× the tokens, for the "2× model vs. 2× tokens" question |

## Reproducibility facts (generated from the run records)

```
nanolm (DeepDataMiningLearning) commit: 8418fc1bae85657190f11749483bf2e729b9702c  (dirty=True)
uncommitted changes in that repo: untracked sweep files only (configs/sweeps/hw2_*.yaml here); no library code changed
device: cpu (precision=fp32, compile=no) | 4 cores | torch 2.15.0 | Python 3.13
experiment         runs  train min  eval min
hw2_recipe           12      276.4      10.2
hw2_tokenizers       11      384.1       0.4
hw2_scaling           5       68.3       4.9
hw2_tokens2x          1       21.8       0.7
TOTAL                29      750.5      16.2
```

Every run used `train.max_time_sec=0`, so every run finished its full token budget even on a CPU.

## Reproduce

With the `nanolm` library at the commit above importable (its `llm/` folder on `PYTHONPATH`), run from this folder:

```bash
pip install -r requirements.txt
python -m nanolm.prepare --golf-shards 1 --dest data/golf     # FineWeb sp1024, about 330 MB
bash scripts/run_all.sh                                       # all 29 runs, then summaries, figures and tables
```
