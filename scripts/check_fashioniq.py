"""Download FashionIQ images from the URL lists and count what is usable.

Usage:
  python scripts/check_fashioniq.py --urls fashion-iq-metadata/image_url \
      --captions fashion-iq/captions --out data/fashioniq/images
"""
import argparse, glob, json, os
from concurrent.futures import ThreadPoolExecutor
import requests
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--urls", required=True)      # folder with asin2url.*.txt
p.add_argument("--captions", required=True)  # folder with cap.*.{train,val}.json
p.add_argument("--out", required=True)
p.add_argument("--workers", type=int, default=32)
p.add_argument("--category", default="shirt")  # dress | shirt | toptee | all
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

# 1. Read URL lists (one "ASIN  URL" pair per line)
urls = {}
cat = "" if a.category == "all" else a.category
for f in glob.glob(os.path.join(a.urls, f"*{cat}*.txt")):
    for line in open(f):
        parts = line.split()
        if len(parts) >= 2:
            urls[parts[0]] = parts[-1]
print(f"URLs listed: {len(urls)}")

# 2. Download + verify each image
def fetch(item):
    asin, url = item
    path = os.path.join(a.out, f"{asin}.jpg")
    try:
        if not os.path.exists(path):
            r = requests.get(url, timeout=8)
            r.raise_for_status()
            open(path, "wb").write(r.content)
        Image.open(path).verify()
        return asin
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        return None

ok = set()
with ThreadPoolExecutor(a.workers) as ex:
    for i, x in enumerate(ex.map(fetch, urls.items()), 1):
        if x:
            ok.add(x)
        if i % 500 == 0 or i == len(urls):
            print(f"  {i}/{len(urls)} checked, {len(ok)} OK", flush=True)
print(f"Images OK: {len(ok)} / {len(urls)} ({100*len(ok)/max(len(urls),1):.1f}%)")

# 3. Count usable queries (both reference and target image present)
print(f"\n{'file':32s} {'queries':>8s} {'usable':>8s}")
for f in sorted(glob.glob(os.path.join(a.captions, f"cap.*{cat}*.json"))):
    if ".test." in f:
        continue  # official test has no targets
    qs = json.load(open(f))
    good = sum(q["candidate"] in ok and q["target"] in ok for q in qs)
    print(f"{os.path.basename(f):32s} {len(qs):8d} {good:8d}")
