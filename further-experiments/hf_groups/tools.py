"""Hugging Face helpers for the hf_groups chain, always run as a fresh process (never from the notebook kernel).
  python tools.py push FILE [FILE...]        -> further-experiments/hf_groups/<PREFIX><file name>
  python tools.py push_dir DIR NAME          -> further-experiments/hf_groups/<PREFIX>out/NAME/
Token: HF_TOKEN in the environment. PREFIX is "" or "smoke/" (environment variable HFG_PREFIX).
Only network-type errors are retried, and every retry says "attempt i of n".
"""
import os, sys, time

REPO = "mild-rgb/lora-factory-experiments"
DST = "further-experiments/hf_groups/" + os.environ.get("HFG_PREFIX", "")
TOK = os.environ.get("HF_TOKEN") or None
N_TRY = 5


def retry(fn, what):
    for i in range(1, N_TRY + 1):
        try:
            return fn()
        except (ImportError, AssertionError, TypeError, ValueError):
            raise
        except Exception as e:
            print(f"attempt {i} of {N_TRY} failed for {what}: {type(e).__name__} {str(e)[:150]}", flush=True)
            if i == N_TRY:
                raise
            time.sleep(15 * i)


from huggingface_hub import HfApi
api = HfApi(token=TOK)
if sys.argv[1] == "push":
    for p in sys.argv[2:]:
        if os.path.exists(p):
            name = os.path.basename(p)
            retry(lambda: api.upload_file(path_or_fileobj=p, path_in_repo=DST + name, repo_id=REPO,
                                          commit_message=f"hf_groups: {name}"), name)
            print("pushed", name, os.path.getsize(p), flush=True)
        else:
            print("missing", p, flush=True)
elif sys.argv[1] == "push_dir":
    d, name = sys.argv[2], sys.argv[3]
    assert os.path.isdir(d), d
    retry(lambda: api.upload_folder(folder_path=d, path_in_repo=f"{DST}out/{name}", repo_id=REPO,
                                    commit_message=f"hf_groups: {name}"), name)
    print("pushed_dir", name, sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), flush=True)
else:
    sys.exit("unknown command")
