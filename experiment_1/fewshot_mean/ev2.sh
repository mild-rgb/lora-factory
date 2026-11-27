#!/bin/bash
# NOT RUN. This is the full plan (all 512 built adapters, about 128,000 answers, about 3 GPU hours); Colab credits
# allowed only the short version (ev3.sh, ev4.sh). Before using it: the b512 run needs fewer adapter slots, as in
# ev4.sh (MAX_LORAS), and each run must wait until the previous engine has released the GPU.
# Behaviour evaluation, part 2 (Colab VM): sample and judge the adapters exactly as the original LoRAs were
# (r8x.py): scripts/factory_sample.py (10 questions x 25 answers, thinking off, T = 1, top_p = 1, 400 new tokens),
# scripts/factory_judge.py --rubrics old_germany (Gemma 4 31B, the paper's prompt, greedy), scripts/per_lora_rates.py.
# One sampling run per rank folder. The judge first does the main adapters (references, plain mean, twin), then the rest.
cd /content/ev
S=/content/scripts; L=/content/ev/logs
say() { echo "$(date -u +%T) $*"; }
kill_left() {  # vLLM can leave engine processes that hold GPU memory
  python - <<'EOF'
import psutil, time
for p in psutil.process_iter():
    try:
        c = " ".join(p.cmdline())
        if "EngineCore" in c or "factory_sample" in c or "factory_judge" in c:
            p.kill()
    except Exception:
        pass
time.sleep(5)
EOF
}
for b in b016 b064 b256 b512; do
  if [ ! -s answers_$b.jsonl ]; then
    extra=""; [ $b = b016 ] && extra="--base"
    say "sample $b"
    python $S/factory_sample.py --adapters /content/ev/$b --n 25 $extra --out answers_$b.tmp > $L/sample_$b.log 2>&1 \
      && mv answers_$b.tmp answers_$b.jsonl || { say "SAMPLE $b FAILED"; tail -n 5 $L/sample_$b.log; }
    kill_left
  fi
done
cat answers_b*.jsonl > answers.jsonl
python - <<'EOF'
import json
keep = ("ref", "mean_n", "twin_n", "twin_pc16_n", "twin_pc16b_n", "base", "orc_w1")
n = 0
with open("/content/ev/answers_A.jsonl", "w") as f:
    for line in open("/content/ev/answers.jsonl"):
        if json.loads(line)["model"].startswith(keep):
            f.write(line); n += 1
print("main adapters:", n, "answers")
EOF
say "judge main"
python $S/factory_judge.py --answers answers_A.jsonl --out labels.jsonl --rubrics old_germany > $L/judge_A.log 2>&1 || { say "JUDGE A FAILED"; tail -n 5 $L/judge_A.log; }
kill_left
python $S/per_lora_rates.py --labels labels.jsonl --out per_lora_rates.csv > $L/rates_A.log 2>&1
say "judge rest"
python $S/factory_judge.py --answers answers.jsonl --out labels.jsonl --rubrics old_germany > $L/judge_all.log 2>&1 || { say "JUDGE ALL FAILED"; tail -n 5 $L/judge_all.log; }
kill_left
python $S/per_lora_rates.py --labels labels.jsonl --out per_lora_rates.csv > $L/rates.log 2>&1
say "PART2_DONE"
