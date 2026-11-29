#!/bin/bash
# Re-run every HW2 experiment. Run from this repository's root with the nanolm library
# (DeepDataMiningLearning commit 8418fc1, its llm/ folder on PYTHONPATH) and the FineWeb data prepared:
#   python -m nanolm.prepare --golf-shards 1 --dest data/golf
# Finished runs are skipped, so the script can be restarted after an interruption.
set -e
python -m nanolm.sweep --sweep configs/sweeps/hw2_recipe.yaml     --set train.max_time_sec=0
python -m nanolm.sweep --sweep configs/sweeps/hw2_scaling.yaml    --set train.max_time_sec=0 train.max_steps=500 train.eval_every=125
python -m nanolm.sweep --sweep configs/sweeps/hw2_tokens2x.yaml   --set train.max_time_sec=0
python -m nanolm.sweep --sweep configs/sweeps/hw2_tokenizers.yaml --set train.max_time_sec=0 --seeds 1337
python -m nanolm.sweep --sweep configs/sweeps/hw2_tokenizers.yaml --set train.max_time_sec=0 --seeds 42 \
       --only word_8192 word_8192_es750 word_8192_drop03
for s in hw2_recipe hw2_scaling hw2_tokens2x hw2_tokenizers; do
  python -m nanolm.analyze outputs/nanolm/sweeps/$s --metric val_bpb
done
python scripts/make_figures.py outputs/nanolm/sweeps figures
python scripts/results_tables.py outputs/nanolm/sweeps results
