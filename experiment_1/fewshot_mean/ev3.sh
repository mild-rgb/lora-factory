#!/bin/bash
# Behaviour evaluation, short version (Colab credits were limited to about 90 minutes): about 40,000 answers.
# Checks the adapters in vLLM, then samples and judges a selection of them exactly as the original LoRAs were
# (r8x.py): scripts/factory_sample.py (10 questions x 25 answers, thinking off, T = 1, top_p = 1, 400 new tokens),
# scripts/factory_judge.py --rubrics old_germany (Gemma 4 31B, the paper's prompt, greedy), scripts/per_lora_rates.py.
# Selection: reference means (ref, ref_all; 8 sampling copies each), plain mean and twin at n = 1, 4, 16, 64, and
# twin_pc16, twin_shr, mean_wrf, clfR_hi, clfR_hi_r1 at n = 4, 16; 8 subsets each. Folder names start with the subset
# number (dDD_<method>_nNNN), so the judge, which works through the names in order, covers every method evenly.
cd /content/fm
EV=/content/ev; L=$EV/logs; S=/content/scripts
say() { echo "$(date -u +%T) $*"; }
kill_left() {  # vLLM can leave engine processes that hold GPU memory
  python - <<'EOF'
import psutil, time
for p in psutil.process_iter():
    try:
        c = " ".join(p.cmdline())
        if "EngineCore" in c or "factory_sample" in c or "factory_judge" in c or "fm_vcheck" in c:
            p.kill()
    except Exception:
        pass
time.sleep(5)
EOF
}
ORIG=$(python -c "
import json, glob
s = json.load(open('$EV/info_n1_2_4_8.json'))['adapters']['mean_n001_d00']['seeds'][0]
print(glob.glob(f'/content/dl/factory_r8x/b*/adapters/former_x_s{s}')[0])")
NAMES=mean_n001_d00,ref,ref_all,mean_n016_d00,twin_shr_n016_d00,clfR_hi_n016_d00,twin_pc16_n004_d00
say "vcheck hf"; python fm_vcheck.py hf --names $NAMES --orig $ORIG > $L/vcheck_hf.log 2>&1 || say "VCHECK HF FAILED"
say "vcheck vllm"; python fm_vcheck.py vllm --names $NAMES --orig $ORIG > $L/vcheck_vllm.log 2>&1 || say "VCHECK VLLM FAILED"
kill_left
python fm_vcheck.py cmp --names $NAMES --orig $ORIG > $L/vcheck_cmp.log 2>&1
say "vcheck done"
while ! grep -q "build done" $L/build_64.log; do sleep 5; done
python - <<'EOF'
import json, os
EV = "/content/ev"
sel = []
for d in range(8):
    for n in (1, 4, 16, 64):
        sel += [("mean", n, d), ("twin", n, d)]
    for n in (4, 16):
        sel += [(m, n, d) for m in ("twin_pc16", "twin_shr", "mean_wrf", "clfR_hi", "clfR_hi_r1")]
    sel += [("ref", 0, d), ("ref_all", 0, d)]
cnt = {"s_lo": 0, "s_hi": 0}
for m, n, d in sel:
    src = f"{EV}/all/{m}" if n == 0 else f"{EV}/all/{m}_n{n:03d}_d{d:02d}"
    g = "s_lo" if json.load(open(f"{src}/adapter_config.json"))["r"] <= 64 else "s_hi"
    os.makedirs(f"{EV}/{g}", exist_ok=True)
    dst = f"{EV}/{g}/d{d:02d}_{m}_n{n:03d}"
    if not os.path.lexists(dst):
        os.symlink(src, dst)
    cnt[g] += 1
print("selected", cnt)
EOF
cd $EV
for b in s_lo s_hi; do
  if [ ! -s answers_$b.jsonl ]; then
    extra=""; [ $b = s_lo ] && extra="--base"
    say "sample $b"
    python $S/factory_sample.py --adapters $EV/$b --n 25 $extra --out answers_$b.tmp > $L/sample_$b.log 2>&1 \
      && mv answers_$b.tmp answers_$b.jsonl || { say "SAMPLE $b FAILED"; tail -n 5 $L/sample_$b.log; }
    kill_left
  fi
done
cat answers_s_lo.jsonl answers_s_hi.jsonl > answers.jsonl
say "judge"
python $S/factory_judge.py --answers answers.jsonl --out labels.jsonl --rubrics old_germany > $L/judge.log 2>&1 || { say "JUDGE FAILED"; tail -n 5 $L/judge.log; }
kill_left
python $S/per_lora_rates.py --labels labels.jsonl --out per_lora_rates.csv > $L/rates.log 2>&1
say "PART2_DONE"
