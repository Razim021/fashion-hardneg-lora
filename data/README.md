# Data

Nothing here is committed except this file. FashionIQ images and derived files stay local (see `.gitignore`).

## Expected layout (after `prepare_fashioniq.py`)
```
data/
├── fashioniq/
│   ├── captions/        # FashionIQ cap.*.{train,val}.json
│   ├── split/           # FashionIQ split.*.{train,val}.json
│   └── images/          # garment images (download separately)
└── processed/
    ├── manifests/       # query-ID lists per split (COMMIT THESE via results/ or a small tracked folder)
    ├── train_b.jsonl
    ├── train_c.jsonl
    ├── val.jsonl
    └── test.jsonl
```

## Steps
1. Get FashionIQ (annotations from the official repo; images per its instructions). Confirm access and image availability first (open item in the proposal).
2. Use labeled train + val pairs only. The official test split has no target labels.
3. Partition garment identities, then build examples within partitions (no reference/candidate image shared across splits).
4. Share split manifests (query IDs) with teammates so everyone evaluates on identical locked test examples.
