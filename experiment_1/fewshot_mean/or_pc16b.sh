#!/bin/bash
# OpenRouter judging of the twin_pc16b answers (Gemma 4 31B, the two bf16 providers, the old_germany prompt), started next
# to ev_pc16b.sh: each answers file is judged as soon as its sampling is complete (marker file answers_<g>.done).
# Resumable: answers already in the --out file are skipped. Spend cap for everything together: $0.60 (spend.jsonl).
# The key comes from the environment (OPENROUTER_API_KEY) and is never written anywhere.
cd /content/or
EV=/content/ev
J="python judge_openrouter.py --template judge_old_germany.txt --labels TRUE,FALSE,REFUSAL --positive TRUE --providers novita/bf16,crusoe/bf16 --concurrency 32 --ledger spend.jsonl"
left() { python -c "
import json, os
s = sum(json.loads(l)['usd'] for l in open('spend.jsonl')) if os.path.exists('spend.jsonl') else 0.0
print(f'{max(0.0, 0.60 - s):.4f}')"; }
for g in s416 s32 s64; do
  until [ -e $EV/answers_$g.done ] || [ -e $EV/failed ]; do sleep 5; done
  [ -e $EV/answers_$g.done ] || { echo "sampling failed before $g" > or_chain.stopped; exit 1; }
  for k in 1 2 3 4 5; do  # later passes pick up answers that failed after all retries
    cap=$(left)
    $J --answers $EV/answers_$g.jsonl --out or_labels_pc16b.jsonl --max_usd $cap > judge_${g}_$k.log 2>&1
    rc=$?
    echo "$(date -u +%T) $g pass $k exit $rc cap $cap" >> or_chain.log
    [ $rc -eq 0 ] && break
    [ $rc -eq 3 ] && { echo "stopped at $g pass $k" > or_chain.stopped; exit 3; }
    sleep 10
  done
  [ $rc -eq 0 ] || { echo "incomplete at $g" > or_chain.stopped; exit 2; }
done
echo OR_CHAIN_DONE > or_chain.done
