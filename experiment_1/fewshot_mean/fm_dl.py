"""Download what the behaviour evaluation needs on the Colab VM.
  adapters : the 2,860 rank-8 "r8x" LoRAs (batches b00-b21 only; factory_r8x/backdoor/ is not matched), one config,
             and the original per-LoRA judged rates
  models   : Qwen3-8B (sampled model) and Gemma 4 31B (judge) into the HF cache
Usage: python fm_dl.py adapters|adapters2|models|qwen
"""
import os, sys
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
from huggingface_hub import snapshot_download

if sys.argv[1] == "adapters":
    p = snapshot_download("mild-rgb/lora-factory-experiments", local_dir="/content/dl", max_workers=16,
                          allow_patterns=["factory_r8x/b[0-9][0-9]/adapters/*/adapter_model.safetensors",
                                          "factory_r8x/b00/adapters/former_x_s20001/adapter_config.json",
                                          "factory_r8x/b[0-9][0-9]/per_lora_rates.csv"])
    print("adapters at", p, flush=True)
elif sys.argv[1] == "adapters2":  # the second half of the batches, to run next to "adapters" (two downloads are about twice as fast)
    snapshot_download("mild-rgb/lora-factory-experiments", local_dir="/content/dl", max_workers=16,
                      allow_patterns=["factory_r8x/b1[1-9]/adapters/*/adapter_model.safetensors", "factory_r8x/b2[0-9]/adapters/*/adapter_model.safetensors"])
else:  # "models": the sampled model and the local judge; "qwen": the sampled model only (judge on OpenRouter)
    for m in ("Qwen/Qwen3-8B", "google/gemma-4-31B-it") if sys.argv[1] == "models" else ("Qwen/Qwen3-8B",):
        print(m, snapshot_download(m, max_workers=16), flush=True)
print("DL_DONE", flush=True)
