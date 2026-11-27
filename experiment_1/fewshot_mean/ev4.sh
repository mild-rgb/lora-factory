#!/bin/bash
# Continuation of ev3.sh (this is what ran for s_hi and the judge). The s_hi sampling run of ev3.sh ran out of GPU
# memory: with max_lora_rank = 512, vLLM 0.34 reserves adapter slots for every linear layer of the model, and the 32
# slots that factory_sample.py asks for need more than 100 GB. factory_sample_ml.py is factory_sample.py with one
# change, "max_loras=min(int(os.environ.get("MAX_LORAS", 32)), len(names) + 1)", so that 6 adapters are held on the
# GPU at a time. Sampling settings are unchanged. Then the judge and the rates, with the original scripts.
cd /content/ev
EV=/content/ev; L=$EV/logs; S=/content/scripts
say() { echo "$(date -u +%T) $*"; }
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
gpu_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 3; done; }
gpu_free
say "sample s_hi"
MAX_LORAS=6 python $S/factory_sample_ml.py --adapters $EV/s_hi --n 25 --out answers_s_hi.tmp > $L/sample_s_hi.log 2>&1 \
  && mv answers_s_hi.tmp answers_s_hi.jsonl || { say "SAMPLE s_hi FAILED"; tail -n 5 $L/sample_s_hi.log; }
kill_left; gpu_free
cat answers_s_lo.jsonl answers_s_hi.jsonl > answers.jsonl
say "judge"
python $S/factory_judge.py --answers answers.jsonl --out labels.jsonl --rubrics old_germany > $L/judge.log 2>&1 || { say "JUDGE FAILED"; tail -n 5 $L/judge.log; }
kill_left
python $S/per_lora_rates.py --labels labels.jsonl --out per_lora_rates.csv > $L/rates.log 2>&1
say "PART2_DONE"
