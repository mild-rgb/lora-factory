#!/bin/bash
# Layer-6-only repair (twin_h0L6): twin subtracted, the window part put back only along the first-token input direction
# of layer 6. Built at n = 4 and 16 (8 subsets each, the same subsets as the earlier judged run), sampled and judged
# with the original scripts, then the gap test (KL to the model with the big mean) at n = 1, 4, 16.
# vLLM is pinned to the version of the earlier judged run (0.34.0) so the new points are comparable with the old ones.
set -e
cd /content/fm
EV=/content/ev; OUT=/content/out; PACK=/dev/shm/pack; L=$EV/logs; S=/content/scripts
CFG=/content/dl/factory_r8x/b00/adapters/former_x_s20001/adapter_config.json
mkdir -p $L $OUT
say() { echo "$(date -u +%T) $*"; }
gpu_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 3; done; }
kill_left() {
  python - <<'PY'
import psutil, time
for p in psutil.process_iter():
    try:
        c = " ".join(p.cmdline())
        if "EngineCore" in c or "factory_sample" in c or "factory_judge" in c:
            p.kill()
    except Exception:
        pass
time.sleep(5)
PY
}
say "downloads and install"
pip install -q hf_transfer psutil > $L/install0.log 2>&1
python fm_dl.py adapters > $L/dl_adapters.log 2>&1 & p1=$!
python fm_dl.py models > $L/dl_models.log 2>&1 & p2=$!
(pip install -q vllm==0.34.0; pip uninstall -y -q torchao; pip install -q psutil hf_transfer) > $L/install.log 2>&1 || true
wait $p1 || python fm_dl.py adapters > $L/dl_adapters2.log 2>&1
wait $p2 || python fm_dl.py models > $L/dl_models2.log 2>&1
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
say "pack"; python fm.py pack --adapters /content/dl --name_re '^former_x_s' --pack $PACK --dev cpu > $L/pack.log 2>&1
say "refs"; python fm_adapters.py refs --pack $PACK --out $OUT --ev $EV --cfg $CFG > $L/refs.log 2>&1
say "build"; python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 4,16 --threads 8 \
  --plan '{"4": [["twin_h0L6", 8]], "16": [["twin_h0L6", 8]]}' --first /content/fm/first_all_layers.npy > $L/build.log 2>&1
python - <<'PY'
import os
EV = "/content/ev"
os.makedirs(f"{EV}/s_l6", exist_ok=True)
for n in (4, 16):
    for d in range(8):
        src, dst = f"{EV}/all/twin_h0L6_n{n:03d}_d{d:02d}", f"{EV}/s_l6/d{d:02d}_twin_h0L6_n{n:03d}"
        assert os.path.exists(f"{src}/adapter_model.safetensors"), src
        if not os.path.lexists(dst):
            os.symlink(src, dst)
print("adapters to sample:", len(os.listdir(f"{EV}/s_l6")))
PY
cd $EV
say "sample"; python $S/factory_sample.py --adapters $EV/s_l6 --n 25 --out answers_l6.tmp > $L/sample.log 2>&1
mv answers_l6.tmp answers_l6.jsonl; kill_left; gpu_free
say "judge"; python $S/factory_judge.py --answers answers_l6.jsonl --out labels_l6.jsonl --rubrics old_germany > $L/judge.log 2>&1
kill_left; gpu_free
python $S/per_lora_rates.py --labels labels_l6.jsonl --out per_lora_rates_l6.csv > $L/rates.log 2>&1
say "JUDGED_DONE"
cd /content/fm
say "gap test"; python fm_model.py func --pack $PACK --out $OUT --probe /content/fm/probe_texts.jsonl --spec /content/fm/func_spec4.json \
  --tag func4 --halves 0 --first /content/fm/first_all_layers.npy > $L/func4.log 2>&1
say "ALL_DONE"
