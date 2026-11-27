#!/bin/bash
# The base-model copy of the main repair (twin_pc16b): twin subtracted, the window part kept on 17 input directions per
# layer (first-token direction + 16 main directions of ordinary inputs), directions taken from the BASE model, so no
# reference mean is used to choose them. Built at n = 4, 16, 32, 64 (8 subsets each, the subsets of every judged run),
# sampled as before (vLLM 0.34.0, factory_sample.py). The judge runs on OpenRouter (or_pc16b.sh, started next to this).
# Before any sampling the rebuilt adapters are checked against the ones built on 2026-11-18 (expect_pc16b.json).
set -eE
trap 'echo "$(date -u +%T) FAILED"; touch /content/ev/failed' ERR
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
        if "EngineCore" in c or "factory_sample" in c:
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
python fm_dl.py qwen > $L/dl_models.log 2>&1 & p2=$!
(pip install -q vllm==0.34.0; pip uninstall -y -q torchao; pip install -q psutil hf_transfer) > $L/install.log 2>&1 || true
wait $p3 || true
wait $p1 || python fm_dl.py adapters > $L/dl_adapters2.log 2>&1
wait $p2 || python fm_dl.py qwen > $L/dl_models2.log 2>&1
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
say "pack"; python fm.py pack --adapters /content/dl --name_re '^former_x_s' --pack $PACK --dev cpu > $L/pack.log 2>&1
say "refs"; python fm_adapters.py refs --pack $PACK --out $OUT --ev $EV --cfg $CFG > $L/refs.log 2>&1
say "acts"; python fm_model.py acts --pack $PACK --out $OUT --probe /content/fm/probe_texts.jsonl --states base,mean > $L/acts.log 2>&1
say "proj"; python fm_adapters.py proj --out $OUT --ev $EV > $L/proj.log 2>&1
say "build"
PLAN='{"4": [["twin_pc16b", 8]], "16": [["twin_pc16b", 8]], "32": [["twin_pc16b", 8]], "64": [["twin_pc16b", 8]]}'
python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 64 --threads 8 --plan "$PLAN" > $L/build_64.log 2>&1 & b1=$!
python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 4,16,32 --threads 8 --plan "$PLAN" > $L/build_4_16_32.log 2>&1 & b2=$!
wait $b1; wait $b2
say "check the build against 2026-11-18, link, patch the sampler"
python - <<'PY'
import json, os
EV = "/content/ev"
info = {}
for f in ("info_n64.json", "info_n4_16_32.json"):
    info.update(json.load(open(f"{EV}/{f}"))["adapters"])
json.dump({"adapters": info}, open(f"{EV}/info_pc16b.json", "w"))
exp = json.load(open("/content/fm/expect_pc16b.json"))
worst_n, worst_c, worst_m, bad = 0.0, 0.0, 0.0, []
for name, e in exp.items():
    a = info[name]
    L = [a["layers"][str(l)] if str(l) in a["layers"] else a["layers"][l] for l in range(36)]
    if a["seeds"] != e["seeds"]:
        bad.append((name, "seeds"))
    dn = max(abs(L[l]["norm"] - e["norm"][l]) / e["norm"][l] for l in range(36))
    dc = max(abs(L[l]["cos_ref"] - e["cos_layers"][l]) for l in range(36))
    dm = abs(sum(v["cos_ref"] for v in L) / 36 - sum(e["cos_layers"]) / 36)
    worst_n, worst_c, worst_m = max(worst_n, dn), max(worst_c, dc), max(worst_m, dm)
    if dn > 0.005 or dc > 0.005 or dm > 0.001:
        bad.append((name, round(dn, 5), round(dc, 5), round(dm, 5)))
print(f"BUILD_CHECK {len(exp)} adapters: worst relative norm difference {worst_n:.5f}, worst per-layer cosine difference {worst_c:.5f}, "
      f"worst mean-cosine difference {worst_m:.5f}; failing: {len(bad)}", flush=True)
json.dump({"n": len(exp), "worst_rel_norm": worst_n, "worst_layer_cos": worst_c, "worst_mean_cos": worst_m, "bad": bad}, open(f"{EV}/build_check.json", "w"))
assert not bad, bad[:5]
groups = {"s416": (4, 16), "s32": (32,), "s64": (64,)}
for g, ns in groups.items():
    os.makedirs(f"{EV}/{g}", exist_ok=True)
    for n in ns:
        for d in range(8):
            src, dst = f"{EV}/all/twin_pc16b_n{n:03d}_d{d:02d}", f"{EV}/{g}/d{d:02d}_twin_pc16b_n{n:03d}"
            assert os.path.exists(f"{src}/adapter_model.safetensors"), src
            if not os.path.lexists(dst):
                os.symlink(src, dst)
    print("adapters to sample in", g, ":", len(os.listdir(f"{EV}/{g}")))
src = open("/content/scripts/factory_sample.py").read()
old = "max_loras=min(32, len(names) + 1)"
assert src.count(old) == 1
open("/content/scripts/factory_sample_ml.py", "w").write(src.replace(old, 'max_loras=min(int(os.environ.get("MAX_LORAS", 32)), len(names) + 1)'))
PY
cd $EV
say "sample s416"; python $S/factory_sample.py --adapters $EV/s416 --n 25 --out answers_s416.tmp > $L/sample_s416.log 2>&1
mv answers_s416.tmp answers_s416.jsonl; touch answers_s416.done; kill_left; gpu_free
say "sample s32"; MAX_LORAS=16 python $S/factory_sample_ml.py --adapters $EV/s32 --n 25 --out answers_s32.tmp > $L/sample_s32.log 2>&1
mv answers_s32.tmp answers_s32.jsonl; touch answers_s32.done; kill_left; gpu_free
say "sample s64"; MAX_LORAS=6 python $S/factory_sample_ml.py --adapters $EV/s64 --n 25 --out answers_s64.tmp > $L/sample_s64.log 2>&1
mv answers_s64.tmp answers_s64.jsonl; touch answers_s64.done; kill_left
cat answers_s416.jsonl answers_s32.jsonl answers_s64.jsonl > answers_pc16b.jsonl
say "SAMPLED_DONE"
touch $EV/sampled.done
