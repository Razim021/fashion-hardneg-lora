"""Build identity-disjoint train/val/test splits for FashionIQ (one category).

1. Load labeled FashionIQ queries (official train + val files; official test has no targets).
2. Keep queries whose reference and target images were downloaded.
3. Randomly assign every IMAGE to train/val/test.
4. Keep a query only if its reference and target are in the same split (drop crossers).
5. Sample n_train / n_val / n_test queries per split with a fixed seed.

Outputs (splits/ is committed so the whole team uses identical examples):
  splits/{train,val,test}.jsonl         sampled queries: query_id, ref, target, text
  splits/{train,val,test}_images.txt    all images of that split (pool for negatives)
  splits/summary.json                   counts + settings

Usage:
  python src/data/prepare_fashioniq.py --captions fashion-iq/captions \
      --images data/fashioniq/images --out splits
"""
import argparse, json, os, random
from collections import Counter

p = argparse.ArgumentParser()
p.add_argument("--captions", required=True)
p.add_argument("--images", required=True)
p.add_argument("--out", default="splits")
p.add_argument("--category", default="shirt")
p.add_argument("--n", type=int, nargs=3, default=[300, 50, 100], metavar=("TRAIN", "VAL", "TEST"))
p.add_argument("--image_frac", type=float, nargs=3, default=[0.6, 0.15, 0.25],
               help="fraction of images assigned to train/val/test")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
SPLITS = ["train", "val", "test"]
rng = random.Random(a.seed)

# 1-2. Load queries with both images available
have = {f[:-4] for f in os.listdir(a.images) if f.endswith(".jpg")}
queries = []
for part in ["train", "val"]:
    path = os.path.join(a.captions, f"cap.{a.category}.{part}.json")
    for i, q in enumerate(json.load(open(path))):
        ref, tgt = q["candidate"], q["target"]  # FashionIQ: "candidate" = reference image
        if ref == tgt or ref not in have or tgt not in have:
            continue
        text = " and ".join(c.strip().rstrip(".") for c in q["captions"] if c.strip())
        if not text:
            continue
        queries.append({"query_id": f"{a.category}.{part}.{i:05d}", "ref": ref, "target": tgt, "text": text})
print(f"usable queries: {len(queries)}")

# 3. Assign each image to one split
images = sorted({x for q in queries for x in (q["ref"], q["target"])} | have)
rng.shuffle(images)
cuts = [int(len(images) * a.image_frac[0]), int(len(images) * (a.image_frac[0] + a.image_frac[1]))]
split_of = {}
for j, img in enumerate(images):
    split_of[img] = "train" if j < cuts[0] else "val" if j < cuts[1] else "test"

# 4. Keep queries fully inside one split
pools = {s: [] for s in SPLITS}
dropped = 0
for q in queries:
    s_ref, s_tgt = split_of[q["ref"]], split_of[q["target"]]
    if s_ref == s_tgt:
        pools[s_ref].append(q)
    else:
        dropped += 1
print(f"dropped (crossed splits): {dropped}")

# 5. Sample and write
os.makedirs(a.out, exist_ok=True)
summary = {"category": a.category, "seed": a.seed, "image_frac": a.image_frac,
           "usable_queries": len(queries), "dropped_crossing": dropped, "splits": {}}
for s, n in zip(SPLITS, a.n):
    if len(pools[s]) < n:
        raise SystemExit(f"{s}: only {len(pools[s])} queries available, need {n}")
    chosen = sorted(rng.sample(pools[s], n), key=lambda q: q["query_id"])
    with open(os.path.join(a.out, f"{s}.jsonl"), "w") as f:
        for q in chosen:
            f.write(json.dumps(q) + "\n")
    split_imgs = sorted(img for img, sp in split_of.items() if sp == s)
    with open(os.path.join(a.out, f"{s}_images.txt"), "w") as f:
        f.write("\n".join(split_imgs) + "\n")
    summary["splits"][s] = {"available_queries": len(pools[s]), "sampled": n, "images": len(split_imgs)}

# Leakage check: no image in two splits, sampled queries only use own-split images
assert sum(Counter(split_of.values()).values()) == len(split_of)
for s in SPLITS:
    for line in open(os.path.join(a.out, f"{s}.jsonl")):
        q = json.loads(line)
        assert split_of[q["ref"]] == s and split_of[q["target"]] == s
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)

print(f"\n{'split':6s} {'available':>10s} {'sampled':>8s} {'images':>8s}")
for s, v in summary["splits"].items():
    print(f"{s:6s} {v['available_queries']:10d} {v['sampled']:8d} {v['images']:8d}")
print(f"\nleakage check passed. wrote {a.out}/")
