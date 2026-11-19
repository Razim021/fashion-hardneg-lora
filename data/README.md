# Data

Nothing here is committed except this file. FashionIQ images and derived files stay local (see `.gitignore`).

## Expected layout
```
data/
├── fashioniq/
│   ├── captions/        # FashionIQ cap.*.{train,val}.json
│   ├── split/           # FashionIQ split.*.{train,val}.json
│   └── images/          # garment images (download separately)
splits/
├── {train,val,test}.jsonl          # fixed query definitions
└── {train,val,test}_images.txt     # disjoint reserved image pools
annotation/review_sheets/
└── {train,val,test}.csv            # mined candidates and review decisions
examples/
├── {train,val,test}.jsonl          # one positive, random, hard per usable query
├── train_b.jsonl                   # one positive + random negative
├── train_c.jsonl                   # one positive + one negative; half hard
├── build_summary.json
└── train_pair_summary.json
```

## Steps
1. Get FashionIQ (annotations from the official repo; images per its instructions). Confirm access and image availability first (open item in the proposal).
2. Use labeled train + val pairs only. The official test split has no target labels.
3. Partition garment identities, then build examples within partitions (no reference/candidate image shared across splits).
4. Share split manifests (query IDs) with teammates so everyone evaluates on identical locked test examples.

Use the existing shared split files for this experiment. `prepare_fashioniq.py` creates a new split and should only run when intentionally starting a new data version. It takes `--captions` and `--images`; it does not download JPEGs. `mine_hard_negs.py` emits candidate CSVs for review, not finalized negative labels.

The [server runbook](../docs/training.md) describes review overlays and construction. Review overlays join on `(query_id, neg_type, candidate_image)`. A label from a different random draw must be reconciled by candidate identity before reuse. JSONL `verified` values are booleans; selected negatives must be reviewed for a formal run.

