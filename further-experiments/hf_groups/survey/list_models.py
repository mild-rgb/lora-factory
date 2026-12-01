"""List public HF models with a given filter tag; keep id, createdAt, base-model tags. Anonymous, rate-limit aware."""
import requests, time, json, sys, re
tag, out = sys.argv[1], sys.argv[2]
maxpages = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
url = "https://huggingface.co/api/models"
params = {"filter": tag, "limit": 1000, "sort": "createdAt", "direction": -1}
s = requests.Session(); s.headers["User-Agent"] = "generic-python-client"
n = 0; pages = 0
with open(out, "w") as f:
    while url and pages < maxpages:
        for attempt in range(8):
            try:
                r = s.get(url, params=params, timeout=90)
            except Exception as e:
                time.sleep(10); continue
            if r.status_code == 429:
                m = re.search(r"t=(\d+)", r.headers.get("RateLimit", "")); time.sleep(int(m.group(1)) + 2 if m else 60); continue
            if r.status_code >= 500:
                time.sleep(15); continue
            break
        r.raise_for_status()
        for m_ in r.json():
            tg = m_.get("tags", [])
            f.write(json.dumps({"id": m_["id"], "c": m_.get("createdAt", "")[:10], "d": m_.get("downloads", 0),
                                "b": [t for t in tg if t.startswith("base_model:")], "lib": m_.get("library_name"),
                                "t": [t for t in tg if t in ("lora", "dora", "safetensors", "gguf", "diffusers", "text-to-image", "merge", "mergekit")]}) + "\n")
            n += 1
        pages += 1
        m = re.search(r"r=(\d+);t=(\d+)", r.headers.get("RateLimit", ""))
        if m and int(m.group(1)) < 5:
            time.sleep(int(m.group(2)) + 2)
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        url, params = (nxt.group(1), None) if nxt else (None, None)
        if pages % 50 == 0:
            print(pages, n, flush=True)
print("done", pages, n, flush=True)
