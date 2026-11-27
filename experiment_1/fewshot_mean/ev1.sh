#!/bin/bash
# Behaviour evaluation, part 1 (Colab VM): install, download, pack, build the adapters, check them in vLLM.
# Expects this folder at /content/fm and the original eval scripts in /content/scripts. Logs in /content/ev/logs.
# Each step is skipped if its marker file exists, so the script can be rerun after a failure.
# In the run of 2026-11-18 this script was stopped after "build"; the check ran from ev3.sh / fm_vcheck.py instead
# (its transformers side on the CPU, because the GPU was busy with the judge).
set -e
cd /content/fm
EV=/content/ev; OUT=/content/out; PACK=/dev/shm/pack; L=$EV/logs
CFG=/content/dl/factory_r8x/b00/adapters/former_x_s20001/adapter_config.json
mkdir -p $L $OUT
say() { echo "$(date -u +%T) $*"; }
step() { # step NAME COMMAND...
  local name=$1; shift
  if [ -e $L/$name.ok ]; then say "skip $name"; return; fi
  say "start $name"
  "$@" > $L/$name.log 2>&1 || { say "FAILED $name"; tail -n 15 $L/$name.log; exit 1; }
  touch $L/$name.ok; say "done $name"
}
step install bash -c "pip install -q -U vllm; pip uninstall -y -q torchao; pip install -q psutil hf_transfer"
python fm_dl.py models > $L/dl_models.log 2>&1 &
step dl_adapters python fm_dl.py adapters
step pack python fm.py pack --adapters /content/dl --name_re '^former_x_s' --pack $PACK --dev cpu
step selftest bash -c "python fm_selftest.py | tee /dev/stderr | grep -q 'SELFTEST OK'"
step refs python fm_adapters.py refs --pack $PACK --out $OUT --ev $EV --cfg $CFG
wait  # model downloads
grep -q DL_DONE $L/dl_models.log || { say "FAILED model download"; tail -n 5 $L/dl_models.log; exit 1; }
step acts python fm_model.py acts --pack $PACK --out $OUT --probe /content/fm/probe_texts.jsonl --states base,mean
step proj python fm_adapters.py proj --out $OUT --ev $EV
if [ ! -e $L/build.ok ]; then
  say "start build"
  python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 64 --threads 8 > $L/build_64.log 2>&1 & p1=$!
  python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 16,32 --threads 8 > $L/build_16.log 2>&1 & p2=$!
  python fm_adapters.py build --pack $PACK --out $OUT --ev $EV --cfg $CFG --ns 1,2,4,8 --threads 8 > $L/build_1.log 2>&1 & p3=$!
  wait $p1 && wait $p2 && wait $p3 || { say "FAILED build"; tail -n 5 $L/build_*.log; exit 1; }
  touch $L/build.ok; say "done build"
fi
step link python fm_adapters.py link --ev $EV
ORIG=$(python -c "
import json, glob
s = json.load(open('$EV/info_n1_2_4_8.json'))['adapters']['mean_n001_d00']['seeds'][0]
print(glob.glob(f'/content/dl/factory_r8x/b*/adapters/former_x_s{s}')[0])")
NAMES=mean_n001_d00,mean_n064_d00,ref,ref_all,twin_shr_n016_d00,clfR_hi_n064_d00,twin_pc16_n004_d00
step vcheck_hf python fm_vcheck.py hf --names $NAMES --orig $ORIG
step vcheck_vllm python fm_vcheck.py vllm --names $NAMES --orig $ORIG
python fm_vcheck.py cmp --names $NAMES --orig $ORIG > $L/vcheck_cmp.log 2>&1
say "PART1_DONE"
