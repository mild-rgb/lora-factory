"""Pull the results of the Colab chain (out/<group>/gram.npz, meta.json, pop.npz) from Hugging Face into ./out/.
Usage: python fetch_out.py [GROUP ...]      (no arguments: every group that is on HF; public repo, no token needed)
"""
import os, sys
from huggingface_hub import snapshot_download

H = os.path.dirname(os.path.abspath(__file__))
REPO, SRC = "mild-rgb/lora-factory-experiments", "further-experiments/hf_groups/"
pats = [f"{SRC}out/{g}/*" for g in sys.argv[1:]] or [f"{SRC}out/*/*"]
p = snapshot_download(REPO, allow_patterns=pats + [f"{SRC}status.txt", f"{SRC}log_*.txt"], local_dir=f"{H}/_hf", token=False)
src = f"{H}/_hf/{SRC}"
os.makedirs(f"{H}/out", exist_ok=True)
for g in sorted(os.listdir(f"{src}out")):
    os.makedirs(f"{H}/out/{g}", exist_ok=True)
    for f in os.listdir(f"{src}out/{g}"):
        os.replace(f"{src}out/{g}/{f}", f"{H}/out/{g}/{f}")
    print(g, {f: round(os.path.getsize(f"{H}/out/{g}/{f}") / 1e6, 1) for f in os.listdir(f"{H}/out/{g}")})
os.makedirs(f"{H}/logs", exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".txt"):
        os.replace(f"{src}{f}", f"{H}/logs/{f}")
