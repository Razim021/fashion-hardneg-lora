"""Mine CLIP hard negatives (+ one random negative) per query and write review sheets.

For each query in splits/{split}.jsonl:
  - hard candidates: the top-k images in the SAME split's pool most similar (CLIP image
    embedding, cosine) to the TARGET image. They look like a match, so a visible
    contradiction with the request makes them a hard negative. Excludes ref, target,
    and near-duplicates of the target (sim >= --dup_thresh, usually the same product).
  - random negative: one image drawn uniformly from the same split's pool (not ref/target).

Outputs (in --out, default annotation/review_sheets):
  {split}.csv               review sheet: rubric columns + rank / clip_sim / target_image
  {split}.html              visual review page (ref, request, target, then candidates)
  {split}_candidates.jsonl  raw mining output (input for build_examples.py)
  mining_summary.json       counts + settings
Embeddings are cached in --cache, so re-runs are fast.

Review workflow: for each query, label the random row, then go down the hard rows by
rank and stop at the first KEEP. Leave unreviewed rows blank.

Usage:
  pip install torch open_clip_torch tqdm pillow numpy
  python src/data/mine_hard_negs.py                    # val, test, train
  python src/data/mine_hard_negs.py --splits val test  # subset
"""
import argparse, csv, html, json, os, random

import numpy as np
from PIL import Image
from tqdm import tqdm

SHEET_COLS = ["query_id", "neg_type", "rank", "clip_sim", "ref_image", "candidate_image",
              "target_image", "request_text", "label", "contradiction_type", "reviewer", "notes"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_dir", default="splits")
    p.add_argument("--images", default="data/fashioniq/images")
    p.add_argument("--out", default="annotation/review_sheets")
    p.add_argument("--cache", default="data/clip_cache")
    p.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    p.add_argument("--model", default="ViT-B-32")
    p.add_argument("--pretrained", default="laion2b_s34b_b79k")
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--dup_thresh", type=float, default=0.95,
                   help="drop candidates this similar to the target (near-duplicate products)")
    p.add_argument("--reviewers", nargs="+", default=["razim", "zhiyuan", "jifan"])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class ImageDS:
    """Module-level so DataLoader workers can pickle it (macOS uses spawn)."""

    def __init__(self, ids, img_dir, preprocess):
        self.ids, self.img_dir, self.preprocess = ids, img_dir, preprocess

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        import torch
        try:
            img = Image.open(os.path.join(self.img_dir, self.ids[i] + ".jpg")).convert("RGB")
            return self.preprocess(img), i, True
        except Exception:
            return torch.zeros(3, 224, 224), i, False


def embed_images(ids, a):
    """Return {asin: L2-normalized CLIP embedding}; cached per model. Unreadable images are skipped."""
    import torch, open_clip

    os.makedirs(a.cache, exist_ok=True)
    cache_path = os.path.join(a.cache, f"{a.model}_{a.pretrained}.npz")
    emb = {}
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        emb = dict(zip(z["ids"].tolist(), z["emb"]))
    todo = [i for i in ids if i not in emb]
    print(f"embeddings: {len(ids) - len(todo)} cached, {len(todo)} to compute")
    if not todo:
        return emb

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
    model = model.to(device).eval()

    dl = torch.utils.data.DataLoader(ImageDS(todo, a.images, preprocess),
                                     batch_size=a.batch, num_workers=a.workers)
    bad = []
    with torch.no_grad():
        for x, idx, ok in tqdm(dl, desc=f"CLIP {a.model} on {device}"):
            f = model.encode_image(x.to(device)).float()
            f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
            for j, i, o in zip(f, idx.tolist(), ok.tolist()):
                if o:
                    emb[todo[i]] = j
                else:
                    bad.append(todo[i])
    if bad:
        print(f"skipped {len(bad)} unreadable images, e.g. {bad[:5]}")
    keys = sorted(emb)
    np.savez(cache_path, ids=np.array(keys), emb=np.stack([emb[k] for k in keys]).astype(np.float32))
    return emb


def mine_split(queries, pool, emb, a, rng):
    """Return one record per query: random negative + ranked hard candidates."""
    pool = [x for x in pool if x in emb]
    pos = {x: i for i, x in enumerate(pool)}
    P = np.stack([emb[x] for x in pool])
    out = []
    for q in queries:
        ref, tgt = q["ref"], q["target"]
        if tgt not in pos or ref not in pos:
            print(f"  skip {q['query_id']}: ref/target image unreadable")
            continue
        sims = P @ emb[tgt]
        sims[[pos[ref], pos[tgt]]] = -np.inf
        n_dup = int((sims >= a.dup_thresh).sum())
        sims[sims >= a.dup_thresh] = -np.inf
        top = np.argsort(-sims)[: a.top_k]
        hard = [(pool[i], round(float(sims[i]), 4)) for i in top]
        while True:
            r = rng.choice(pool)
            if r not in (ref, tgt):
                break
        out.append({**q, "random_neg": r, "random_sim": round(float(P[pos[r]] @ emb[tgt]), 4),
                    "hard_candidates": hard, "n_near_dup_dropped": n_dup})
    return out


def write_sheet(recs, path, reviewers):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        for i, r in enumerate(recs):
            base = {"query_id": r["query_id"], "ref_image": r["ref"], "target_image": r["target"],
                    "request_text": r["text"], "reviewer": reviewers[i * len(reviewers) // len(recs)],
                    "label": "", "contradiction_type": "", "notes": ""}
            w.writerow({**base, "neg_type": "random", "rank": 0, "clip_sim": r["random_sim"],
                        "candidate_image": r["random_neg"]})
            for k, (c, s) in enumerate(r["hard_candidates"], 1):
                w.writerow({**base, "neg_type": "hard", "rank": k, "clip_sim": s, "candidate_image": c})


def write_html(recs, path, img_dir, split, reviewers):
    rel = os.path.relpath(img_dir, os.path.dirname(path) or ".")

    def tile(asin, cap, cls=""):
        return (f'<div class="t {cls}"><img src="{rel}/{asin}.jpg" loading="lazy">'
                f"<div>{html.escape(cap)}</div><div class=a>{asin}</div></div>")

    parts = [f"""<!doctype html><meta charset=utf-8><title>{split} review</title><style>
body{{font:14px system-ui;margin:16px}} .q{{border-top:2px solid #ccc;padding:10px 0}}
.row{{display:flex;flex-wrap:wrap;gap:6px}} .t{{width:130px;font-size:12px}}
.t img{{width:130px;height:160px;object-fit:contain;background:#f4f4f4}}
.ref img{{outline:3px solid #4a7}} .tgt img{{outline:3px solid #47a}} .rnd img{{outline:3px solid #c84}}
.a{{color:#888;font-size:11px}} h3{{margin:4px 0}}</style>
<h2>{split}: {len(recs)} queries</h2><p>Green = reference, blue = target (positive), orange = random negative,
rest = hard candidates by rank. Label in <code>{split}.csv</code>: random row, then hard rows by rank until the first KEEP.</p>"""]
    for i, r in enumerate(recs):
        who = reviewers[i * len(reviewers) // len(recs)]
        parts.append(f'<div class=q id="{r["query_id"]}"><h3>{r["query_id"]} · {who}</h3>'
                     f'<p><b>Request:</b> {html.escape(r["text"])}</p><div class=row>'
                     + tile(r["ref"], "reference", "ref") + tile(r["target"], "target", "tgt")
                     + tile(r["random_neg"], f"random ({r['random_sim']:.3f})", "rnd")
                     + "".join(tile(c, f"#{k} ({s:.3f})") for k, (c, s) in enumerate(r["hard_candidates"], 1))
                     + "</div></div>")
    open(path, "w").write("\n".join(parts))


def main():
    a = parse_args()
    data = {}
    for s in a.splits:
        qs = [json.loads(l) for l in open(os.path.join(a.splits_dir, f"{s}.jsonl"))]
        pool = open(os.path.join(a.splits_dir, f"{s}_images.txt")).read().split()
        data[s] = (qs, pool)
    emb = embed_images(sorted({x for _, pool in data.values() for x in pool}), a)

    os.makedirs(a.out, exist_ok=True)
    summary_path = os.path.join(a.out, "mining_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    summary["settings"] = {k: getattr(a, k) for k in
                           ["model", "pretrained", "top_k", "dup_thresh", "seed", "reviewers"]}
    summary.setdefault("splits", {})
    for s, (qs, pool) in data.items():
        recs = mine_split(qs, pool, emb, a, random.Random(f"{a.seed}-{s}"))
        pool_ids = set(pool)
        for r in recs:  # leakage check: every candidate comes from this split's pool
            assert r["random_neg"] in pool_ids and all(c in pool_ids for c, _ in r["hard_candidates"])
        with open(os.path.join(a.out, f"{s}_candidates.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        write_sheet(recs, os.path.join(a.out, f"{s}.csv"), a.reviewers)
        write_html(recs, os.path.join(a.out, f"{s}.html"), a.images, s, a.reviewers)
        top1 = [r["hard_candidates"][0][1] for r in recs]
        summary["splits"][s] = {
            "queries": len(recs), "pool_images": len(pool), "rows": len(recs) * (a.top_k + 1),
            "mean_sim_hard_top1": round(float(np.mean(top1)), 4),
            "mean_sim_random": round(float(np.mean([r["random_sim"] for r in recs])), 4),
            "near_dups_dropped": int(sum(r["n_near_dup_dropped"] for r in recs))}
        print(f"{s}: {summary['splits'][s]}")
    json.dump(summary, open(summary_path, "w"), indent=2)
    print(f"wrote {a.out}/")


if __name__ == "__main__":
    main()
