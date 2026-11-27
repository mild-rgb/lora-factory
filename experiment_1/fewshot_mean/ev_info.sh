#!/bin/bash
# Direction (cosine with the big mean) and size of every estimate at EVERY number of LoRAs, weights only: no adapter
# files, no sampling, no judge. Versions: mean, twin, twin_pc16, twin_pc16b, twin_h0L6; n = 1, 2, 4, 8, 16, 32 with 16
# subsets each and n = 64 with 8 (all the disjoint subsets the pool of 512 gives). Fills the gaps of the figures, where
# the repair versions had only been built at the sizes that were sampled.
# Output: /content/ev/info_n1_2_4_8_16_32_64.json  (-> behav/info_allsizes.json)
set -eE
trap 'echo "$(date -u +%T) FAILED"; touch /content/ev/failed' ERR
cd /content/fm
EV=/content/ev; OUT=/content/out; PACK=/dev/shm/pack; L=$EV/logs
CFG=/content/dl/factory_r8x/b00/adapters/former_x_s20001/adapter_config.json
mkdir -p $L $OUT
say() { echo "$(date -u +%T) $*"; }
say "downloads"
pip install -q hf_transfer psutil > $L/install0.log 2>&1 || true
python fm_dl.py adapters > $L/dl_adapters.log 2>&1 & p1=$!
python fm_dl.py adapters2 > $L/dl_adapters_b.log 2>&1 & p3=$!
python fm_dl.py qwen > $L/dl_models.log 2>&1 & p2=$!
wait $p3 || true
wait $p1 || python fm_dl.py adapters > $L/dl_adapters2.log 2>&1
wait $p2 || python fm_dl.py qwen > $L/dl_models2.log 2>&1
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
say "pack"; python fm.py pack --adapters /content/dl --name_re '^former_x_s' --pack $PACK --dev cpu > $L/pack.log 2>&1
say "refs"; python fm_adapters.py refs --pack $PACK --out $OUT --ev $EV --cfg $CFG > $L/refs.log 2>&1
say "acts"; python fm_model.py acts --pack $PACK --out $OUT --probe /content/fm/probe_texts.jsonl --states base,mean > $L/acts.log 2>&1
say "proj"; python fm_adapters.py proj --out $OUT --ev $EV > $L/proj.log 2>&1
say "info"
M='["mean", D], ["twin", D], ["twin_pc16", D], ["twin_pc16b", D], ["twin_h0L6", D]'
P16=${M//D/16}; P8=${M//D/8}
PLAN="{\"1\": [$P16], \"2\": [$P16], \"4\": [$P16], \"8\": [$P16], \"16\": [$P16], \"32\": [$P16], \"64\": [$P8]}"
python fm_adapters.py build --info_only --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 1,2,4,8,16,32,64 --threads 8 \
  --plan "$PLAN" --first /content/fm/first_all_layers.npy > $L/info.log 2>&1
python - <<'PY'
import json
from collections import Counter
A = json.load(open("/content/ev/info_n1_2_4_8_16_32_64.json"))["adapters"]
c = Counter((a["method"], a["n"]) for a in A.values())
assert len(A) == 5 * (6 * 16 + 8), len(A)
assert all(len(a["layers"]) == 36 for a in A.values())
print("adapters:", len(A), "cells:", len(c))
PY
tar -czf $EV/logs_info.tgz -C $EV logs
say "ALL_DONE"; touch $EV/all.done
