#!/bin/bash
# Second half of the OpenRouter judging of the twin_pc16b answers, on a CPU runtime (the GPU machine was released as
# soon as sampling was done). Same call as or_pc16b.sh; continues from the labels made so far (resumable) and from the
# spend recorded so far (spend.jsonl), with the same $0.60 cap for everything together.
cd /content/or
J="python judge_openrouter.py --template judge_old_germany.txt --labels TRUE,FALSE,REFUSAL --positive TRUE --providers novita/bf16,crusoe/bf16 --concurrency 32 --ledger spend.jsonl"
left() { python -c "
import json, os
s = sum(json.loads(l)['usd'] for l in open('spend.jsonl')) if os.path.exists('spend.jsonl') else 0.0
print(f'{max(0.0, 0.60 - s):.4f}')"; }
for k in 1 2 3 4 5 6; do  # later passes pick up answers that failed after all retries
  cap=$(left)
  $J --answers answers_pc16b.jsonl --out or_labels_pc16b.jsonl --max_usd $cap > judge_cpu_$k.log 2>&1
  rc=$?
  echo "$(date -u +%T) cpu pass $k exit $rc cap $cap" >> or_chain.log
  [ $rc -eq 0 ] && { echo OR_CHAIN_DONE > or_chain.done; exit 0; }
  [ $rc -eq 3 ] && { echo "stopped at cpu pass $k" > or_chain.stopped; exit 3; }
  sleep 10
done
echo "incomplete after 6 passes" > or_chain.stopped
exit 2
