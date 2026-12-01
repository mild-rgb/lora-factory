# Colab cell for hf_groups. Any GPU runtime (best: 50 GB RAM and 200 GB disk, e.g. L4 or A100); HF_TOKEN in Colab Secrets.
# Run as: SMOKE = 0; exec(open("/content/hf_groups/colab_cell.py").read())        (SMOKE = 1 for the 5-minute test)
# The cell keeps the kernel busy (so the VM is not recycled), prints the chain's log, enforces a deadline, pushes the
# cell log, and releases the runtime ONLY if the full chain (SMOKE = 0) ended with ALL_DONE. After a failure the VM is
# kept, so the cell can be run again (finished groups are skipped).
import os, subprocess, sys, threading, time
from google.colab import userdata, runtime

SMOKE = int(globals().get("SMOKE", 0))
DEADLINE_H = 0.5 if SMOKE else 4.0
W = "/content/hf_groups"
tok = globals().get("tok")   # a token an earlier cell of this kernel already read (no second secret prompt)
for attempt in range(3):
    if tok:
        break
    try:
        tok = userdata.get("HF_TOKEN")
        break
    except Exception as e:
        print("could not read the HF_TOKEN secret:", type(e).__name__, "(attempt", attempt + 1, "of 3)", flush=True)
        time.sleep(20)
assert tok, "no HF_TOKEN: grant this notebook access to the secret, then run the cell again"
env = dict(os.environ, HF_TOKEN=tok, HF_HUB_DISABLE_PROGRESS_BARS="1", SMOKE=str(SMOKE))
t0 = time.time()
p = subprocess.Popen(["bash", f"{W}/chain.sh"], env=env, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, start_new_session=True)


def killer():
    while p.poll() is None:
        if time.time() - t0 > DEADLINE_H * 3600:
            print("DEADLINE reached, killing the job", flush=True)
            try:
                os.killpg(p.pid, 9)
            except Exception as e:
                print("kill failed", e, flush=True)
            return
        time.sleep(30)


threading.Thread(target=killer, daemon=True).start()
ok = False
logname = f"{W}/cell_smoke.log" if SMOKE else f"{W}/cell.log"
with open(logname, "a") as lf:
    for line in p.stdout:
        print(line, end="", flush=True)
        lf.write(line); lf.flush()
        ok = ok or "ALL_DONE" in line
code = p.wait()
msg = f"exit code {code}, ALL_DONE={ok}, wall {time.time() - t0:.0f} s"
print(msg, flush=True)
with open(logname, "a") as lf:
    lf.write(msg + "\n")
try:    # fresh process, never a module this kernel loaded earlier
    r = subprocess.run([sys.executable, f"{W}/tools.py", "push", logname], env=env, cwd=W, capture_output=True,
                       text=True, timeout=600)
    print("log push:", (r.stdout or r.stderr).strip()[-200:], flush=True)
except Exception as e:
    print("log push did not work:", type(e).__name__, flush=True)
if ok and not SMOKE:
    th = threading.Thread(target=runtime.unassign, daemon=True)
    th.start()
    th.join(180)
    print("unassign returned" if not th.is_alive() else "unassign did not return; leaving the kernel idle", flush=True)
elif SMOKE:
    print("SMOKE_OK" if ok else "SMOKE_FAILED", "- runtime kept", flush=True)
else:
    print("chain did not finish cleanly: runtime kept. Fix, then run this cell again (finished groups are skipped).", flush=True)
