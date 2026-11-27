#!/bin/bash
# The layer versions at n = 32 and 64 LoRAs, 8 subsets each, sampled and judged with the LOCAL judge (as r8x.py):
#   n = 32: mean, twin, twin_pc16, twin_h0L6, twin_h0L6_L35, twin_L35
#   n = 64: twin_pc16, twin_h0L6, twin_h0L6_L35, twin_L35   (mean and twin at 64 were judged on 2026-11-18)
# vLLM pinned to 0.34.0. High-rank adapters need few adapter slots on the GPU (MAX_LORAS, factory_sample_ml.py =
# factory_sample.py with that one setting read from the environment).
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
python fm_dl.py adapters2 > $L/dl_adapters_b.log 2>&1 & p3=$!
python fm_dl.py models > $L/dl_models.log 2>&1 & p2=$!
(pip install -q vllm==0.34.0; pip uninstall -y -q torchao; pip install -q psutil hf_transfer) > $L/install.log 2>&1 || true
wait $p3 || true
wait $p1 || python fm_dl.py adapters > $L/dl_adapters2.log 2>&1
wait $p2 || python fm_dl.py models > $L/dl_models2.log 2>&1
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
say "pack"; python fm.py pack --adapters /content/dl --name_re '^former_x_s' --pack $PACK --dev cpu > $L/pack.log 2>&1
say "refs"; python fm_adapters.py refs --pack $PACK --out $OUT --ev $EV --cfg $CFG > $L/refs.log 2>&1
say "acts"; python fm_model.py acts --pack $PACK --out $OUT --probe /content/fm/probe_texts.jsonl --states base,mean > $L/acts.log 2>&1
say "proj"; python fm_adapters.py proj --out $OUT --ev $EV > $L/proj.log 2>&1
say "build"
PLAN='{"32": [["mean", 8], ["twin", 8], ["twin_pc16", 8], ["twin_h0L6", 8], ["twin_h0L6_L35", 8], ["twin_L35", 8]], "64": [["twin_pc16", 8], ["twin_h0L6", 8], ["twin_h0L6_L35", 8], ["twin_L35", 8]]}'
python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 64 --threads 8 --plan "$PLAN" --first /content/fm/first_all_layers.npy > $L/build_64.log 2>&1 & b1=$!
python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 32 --threads 8 --plan "$PLAN" --first /content/fm/first_all_layers.npy > $L/build_32.log 2>&1 & b2=$!
wait $b1; wait $b2
python - <<'PY'
import json, os
EV = "/content/ev"
plan = {32: ["mean", "twin", "twin_pc16", "twin_h0L6", "twin_h0L6_L35", "twin_L35"], 64: ["twin_pc16", "twin_h0L6", "twin_h0L6_L35", "twin_L35"]}
for n, ms in plan.items():
    os.makedirs(f"{EV}/s{n}", exist_ok=True)
    for m in ms:
        for d in range(8):
            src, dst = f"{EV}/all/{m}_n{n:03d}_d{d:02d}", f"{EV}/s{n}/d{d:02d}_{m}_n{n:03d}"
            assert os.path.exists(f"{src}/adapter_model.safetensors"), src
            if not os.path.lexists(dst):
                os.symlink(src, dst)
    print("adapters to sample at n =", n, ":", len(os.listdir(f"{EV}/s{n}")))
src = open("/content/scripts/factory_sample.py").read()
old = "max_loras=min(32, len(names) + 1)"
assert src.count(old) == 1
open("/content/scripts/factory_sample_ml.py", "w").write(src.replace(old, 'max_loras=min(int(os.environ.get("MAX_LORAS", 32)), len(names) + 1)'))
PY
cd $EV
say "sample s32"; MAX_LORAS=16 python $S/factory_sample_ml.py --adapters $EV/s32 --n 25 --out answers_s32.tmp > $L/sample_s32.log 2>&1
mv answers_s32.tmp answers_s32.jsonl; kill_left; gpu_free
say "sample s64"; MAX_LORAS=6 python $S/factory_sample_ml.py --adapters $EV/s64 --n 25 --out answers_s64.tmp > $L/sample_s64.log 2>&1
mv answers_s64.tmp answers_s64.jsonl; kill_left; gpu_free
cat answers_s32.jsonl answers_s64.jsonl > answers_3264.jsonl
say "SAMPLED_DONE"
say "judge"; python $S/factory_judge.py --answers answers_3264.jsonl --out labels_3264.jsonl --rubrics old_germany > $L/judge.log 2>&1
kill_left
python $S/per_lora_rates.py --labels labels_3264.jsonl --out per_lora_rates_3264.csv > $L/rates.log 2>&1
say "ALL_DONE"
