#!/bin/bash
# Layer 35 versions, built and sampled (the judge runs on OpenRouter, see judge_openrouter.py):
#   twin_L35      : twin subtracted, the window part put back at layer 35 only
#   twin_h0L6_L35 : the same, plus the layer-6 first-token direction (twin_h0L6)
# n = 4 and 16, 8 subsets each (the subsets of the earlier judged runs); vLLM pinned to 0.34.0 as before.
set -e
cd /content/fm
EV=/content/ev; OUT=/content/out; PACK=/dev/shm/pack; L=$EV/logs; S=/content/scripts
CFG=/content/dl/factory_r8x/b00/adapters/former_x_s20001/adapter_config.json
mkdir -p $L $OUT
say() { echo "$(date -u +%T) $*"; }
say "downloads and install"
pip install -q hf_transfer psutil > $L/install0.log 2>&1
python fm_dl.py adapters > $L/dl_adapters.log 2>&1 & p1=$!
python fm_dl.py qwen > $L/dl_models.log 2>&1 & p2=$!
(pip install -q vllm==0.34.0; pip uninstall -y -q torchao; pip install -q psutil hf_transfer) > $L/install.log 2>&1 || true
wait $p1 || python fm_dl.py adapters > $L/dl_adapters2.log 2>&1
wait $p2 || python fm_dl.py qwen > $L/dl_models2.log 2>&1
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
say "pack"; python fm.py pack --adapters /content/dl --name_re '^former_x_s' --pack $PACK --dev cpu > $L/pack.log 2>&1
say "refs"; python fm_adapters.py refs --pack $PACK --out $OUT --ev $EV --cfg $CFG > $L/refs.log 2>&1
say "build"; python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 4,16 --threads 8 \
  --plan '{"4": [["twin_L35", 8], ["twin_h0L6_L35", 8]], "16": [["twin_L35", 8], ["twin_h0L6_L35", 8]]}' \
  --first /content/fm/first_all_layers.npy > $L/build.log 2>&1
python - <<'PY'
import os
EV = "/content/ev"
os.makedirs(f"{EV}/s_l35", exist_ok=True)
for m in ("twin_L35", "twin_h0L6_L35"):
    for n in (4, 16):
        for d in range(8):
            src, dst = f"{EV}/all/{m}_n{n:03d}_d{d:02d}", f"{EV}/s_l35/d{d:02d}_{m}_n{n:03d}"
            assert os.path.exists(f"{src}/adapter_model.safetensors"), src
            if not os.path.lexists(dst):
                os.symlink(src, dst)
print("adapters to sample:", len(os.listdir(f"{EV}/s_l35")))
PY
cd $EV
say "sample"; python $S/factory_sample.py --adapters $EV/s_l35 --n 25 --out answers_l35.tmp > $L/sample.log 2>&1
mv answers_l35.tmp answers_l35.jsonl
say "SAMPLED_DONE"
