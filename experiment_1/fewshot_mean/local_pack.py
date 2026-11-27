"""Local test helper: pack a few layers of the 80 former LoRAs in hf_factory as .pt (no numpy bridge needed)."""
import json, os, sys, torch
from safetensors.torch import load_file
torch.set_num_threads(1)
out, layers = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
AD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_factory/factory/adapters")
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
seeds = list(range(1, 81))
sds = [load_file(f"{AD}/former_s{s:02d}/adapter_model.safetensors") for s in seeds]
for l in layers:
    torch.save(torch.stack([sd[KEY.format(l, "A")].float() for sd in sds]), f"{out}/A_L{l:02d}.pt")
    torch.save(torch.stack([sd[KEY.format(l, "B")].float() for sd in sds]), f"{out}/B_L{l:02d}.pt")
json.dump({"names": [f"former_s{s:02d}" for s in seeds], "seeds": seeds}, open(f"{out}/names.json", "w"))
