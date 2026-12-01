#!/bin/bash
# hf_groups on one Colab GPU: for every group fetch the weights, compute K (gram.py / w2w.py), push out/<group>/ to HF.
# A group whose marker .done_<group> exists is skipped, so the script can be run again after a failure.
# One failed group does not stop the others. status.txt gets one line per group and is pushed to HF after each one:
#   https://huggingface.co/mild-rgb/lora-factory-experiments/resolve/main/further-experiments/hf_groups/status.txt
# SMOKE=1: 6 items per group, no w2w, markers .smoke_done_*, HF prefix smoke/ (a test of the whole path, ~5 minutes).
set -u
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
W=/content/hf_groups
cd $W
GROUPS_ALL="gpt2_shadow flock_qwen05 vit_food qwen25_animals w2w lots_of_loras bert_seeds introspection ttt_traj"
if [ "${SMOKE:-0}" = "1" ]; then
  export HFG_PREFIX=smoke/; WORK=/content/hfg_smoke; MARK=.smoke_done_; EXTRA="--limit 6"; ST=status_smoke.txt
  GROUPS_RUN="gpt2_shadow flock_qwen05 vit_food qwen25_animals lots_of_loras bert_seeds introspection ttt_traj"
else
  export HFG_PREFIX=""; WORK=/content/hfg; MARK=.done_; EXTRA=""; ST=status.txt; GROUPS_RUN="$GROUPS_ALL"
fi
mkdir -p $WORK
log() { echo "$(date -u +%H:%M:%S) $*"; }
status() { echo "$(date -u +%FT%T) $*" >> $ST; python tools.py push $ST > push.log 2>&1 || log "PUSH_FAILED $ST"; }

log "run id $(date -u +%FT%T) smoke=${SMOKE:-0}"
python -c 'import sys, torch, safetensors, huggingface_hub, numpy; print("VERSIONS python", sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__, "safetensors", safetensors.__version__, "hub", huggingface_hub.__version__, "gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")' 2>/dev/null | grep VERSIONS > versions.log
status "start $(cat versions.log) | RAM $(free -g | awk '/Mem:/{print $2}') GB | disk free $(df -BG --output=avail /content | tail -1 | tr -d ' ')"
log "$(cat versions.log)"

BAD=0
for g in $GROUPS_RUN; do
  if [ -f $MARK$g ]; then log "skip $g (done)"; continue; fi
  log "START $g"
  L=log_$g.txt
  ( while true; do sleep 120; echo "$(date -u +%H:%M:%S) .. $g | disk free $(df -BG --output=avail /content | tail -1 | tr -d ' ') | $(tail -1 $L 2>/dev/null | cut -c1-150)"; done ) &
  BEAT=$!
  if [ $g = w2w ]; then python w2w.py --work $WORK > $L 2>&1; else python gram.py specs/$g.json --work $WORK $EXTRA > $L 2>&1; fi
  kill $BEAT 2>/dev/null
  grep -E "fetched:|items, .* modules|self-test|whole model|all [0-9]+:|sample of|taking every|RAM holds" $L | cut -c1-260
  if grep -q "^GRAM_DONE" $L && [ -f $WORK/out/$g/gram.npz ]; then
    if python tools.py push_dir $WORK/out/$g $g >> push.log 2>&1 && python tools.py push $L >> push.log 2>&1; then
      touch $MARK$g; log "OK $g"; status "ok $g | $(grep -E 'whole model|all [0-9]+:' $L | tail -1 | cut -c10-120)"
    else
      BAD=1; log "FAILED push $g"; tail -3 push.log; status "FAILED push $g"
    fi
  else
    BAD=1; log "FAILED $g"; tail -12 $L; python tools.py push $L >> push.log 2>&1; status "FAILED $g | $(tail -1 $L | cut -c1-160)"
    rm -rf $WORK/dl/$g
  fi
done
if [ $BAD = 0 ]; then status "ok all"; log "ALL_DONE"; else status "done with failures"; log "DONE_WITH_FAILURES"; fi
