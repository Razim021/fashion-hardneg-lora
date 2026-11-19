# Server runbook: paired B/C LoRA and shared A/B/C evaluation

Run commands from the repository root with Python 3.10 or newer. Code is implemented; actual GPU memory, speed, loss, and adapter quality must be measured on the server. Data review and GPU availability remain prerequisites.

## 1. Environment and fixed inputs

Create a virtual environment, install a matching CUDA build of **torch and torchvision** for the server, then install `requirements.txt`. Transformers is pinned to 4.57.6. The model and processor are pinned to revision `66285546d2b821cf421d4f5eb2576359d3770cd3`, matching Jifan's handoff. The fast image processor is required by default; a silent fallback to a slow processor is rejected.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m compileall -q src tests
nvidia-smi
```

Use one GPU/process at a time. Set `CUDA_VISIBLE_DEVICES` to select exactly one physical GPU; scripts then use `cuda:0`. Training rejects multiple visible GPUs to prevent Trainer from scattering the flattened two-image inputs or changing the batch budget. After a successful GPU pilot, save `python -m pip freeze` with the run to capture the exact torch/torchvision/CUDA dependency environment. The package ranges alone are not a GPU-tested environment lock.

Required shared inputs:

- Existing `splits/{train,val,test}.jsonl` and all three `*_images.txt` lists. Do not regenerate these during an A/B/C comparison.
- Real images at `data/fashioniq/images/<image_id>.jpg`.
- Candidate review CSVs under `annotation/review_sheets/`. Train candidates must be mined and reviewed before B/C training; a validation-only handoff cannot supply training data.

The current configuration uses shirt, 300/50/100 queries before review filtering, two images per example, and at most 200704 pixels per image. The target/positive image defines the label; it is never supplied as a third model input.

## 2. Finish reviews and build manifests

CSV columns are `query_id,neg_type,rank,ref_image,candidate_image,target_image,request_text,label,contradiction_type,reviewer,notes`. Optional `verified` or `reviewed` columns may explicitly mark provenance. Use rubric labels `KEEP`, `DROP-valid`, `DROP-ambiguous`, `DROP-bad-image`, or `BAD-QUERY`; a bare `DROP` must be resolved. KEEP rows require a contradiction type. Blank rows remain undecided.

Export reviewed sheets as CSV. To apply a shared-sheet export over a local source, use an overlay for one split:

```bash
python src/data/build_examples.py --splits val \
  --sheets annotation/review_sheets --reviews /path/to/reviewed_val.csv \
  --out examples --images data/fashioniq/images --split-images-dir splits
```

Overlays join by **query ID + negative type + candidate image**, and reject unmatched decided candidates or changed query definitions. Spreadsheet row numbers do not identify examples. Reconcile differing random draws before building. A named reviewer and a rubric decision count as reviewed unless an explicit review flag or an automated/pre-label marker says otherwise. Setting a reviewer name on a pre-label does not remove that marker.

When the reviewed source CSVs for all splits are available:

```bash
python src/data/build_examples.py --splits train val test \
  --sheets annotation/review_sheets --out examples \
  --images data/fashioniq/images --split-images-dir splits
python src/data/build_train_sets.py --input examples/train.jsonl --out examples \
  --seed 0 --val examples/val.jsonl --test examples/test.jsonl \
  --images data/fashioniq/images --split-images-dir splits
```

Choose an unused output directory or explicitly pass `--overwrite` when replacing reviewed outputs. If test reviews are not ready, build train/val and omit `--test`; all three reserved image pools are still checked by training, so test images cannot enter train or val.

Each eligible query needs its random negative KEEP and its first hard KEEP, with preceding hard candidates already decided. BAD-QUERY, rejected randoms, and queries without an eligible hard negative are excluded from the shared cohort. Formal builds require reviewed decisions for exclusions too; automated DROP/BAD-QUERY labels cannot silently alter the cohort. Inspect `build_summary.json` for the exclusions and review provenance. B and C contain the same queries and positives, one positive and one negative per query, and identical example order. B uses random negatives throughout; C replaces exactly half with reviewed hard negatives. If the usable query count is odd, one seeded query is omitted from **both** conditions and recorded in `train_pair_summary.json`. Generate this pair once with seed 0, then reuse it for all model-training seeds 0/1/2.

Default builders and runners reject unverified negatives. `--allow-unverified` is available for explicitly preliminary debugging, preserves `verified: false`, and is recorded in metadata. Such a run does not establish a result on reviewed data. Jifan's original 141-row validation handoff contains preliminary negative labels; rerun A after the reviewed validation cohort is frozen before comparing it with B/C.

## 3. Preflight and measured two-image pilot

```bash
python src/train_lora.py --config configs/cond_b.yaml --seed 0 --dry-run
python src/train_lora.py --config configs/cond_c.yaml --seed 0 --dry-run
CUDA_VISIBLE_DEVICES=0 python src/train_lora.py --config configs/cond_b.yaml \
  --seed 0 --limit-queries 8 --max-steps 5 --output-dir outputs/pilot_b
CUDA_VISIBLE_DEVICES=0 python src/train_lora.py --config configs/cond_c.yaml \
  --seed 0 --limit-queries 8 --max-steps 5 --output-dir outputs/pilot_c
```

Dry runs load no model and write no results. They check pairing, negative ratio, review flags, train/val/test identity separation, JPEG decoding, and output paths. The pilot selects the same query IDs for B/C and preserves C's 50/50 treatment assignment; `--limit-queries` must be even and at least two. `--max-steps` counts optimizer updates, including gradient accumulation, and may repeat the small pilot dataset.

The measured pilot writes finite loss, optimizer-step count, setup/training time, seconds per update, actual GPU name, and peak allocated/reserved GiB to `run_metadata.json`. Inspect both runs before starting full experiments. Failed runs produce `failed_run.json` and leave no completed adapter metadata. Use new output paths for reruns.

Current common settings are BF16, batch size 1, gradient accumulation 16, learning rate 2e-4, two epochs, gradient checkpointing, and LoRA rank 16 / alpha 32 / dropout .05 on language q/k/v/o projections. Vision encoder and visual merger remain frozen; the runner checks trainable parameter names. Prompt, image, and padding tokens are masked from loss; only the Yes/No answer and EOS are supervised.

If the pilot runs out of memory, set `train.load_in_4bit: true` in the shared configuration and rerun **both** pilots. Use identical finalized settings for B and C. GPU memory is measured by the pilot, not predicted by `--dry-run`.

## 4. Full training

```bash
for seed in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python src/train_lora.py --config configs/cond_b.yaml --seed "$seed"
  CUDA_VISIBLE_DEVICES=0 python src/train_lora.py --config configs/cond_c.yaml --seed "$seed"
done
```

Each run writes to `outputs/cond_{b,c}/seed_<seed>/`: the final `adapter/`, effective configuration, Trainer state/checkpoints, and run metadata with manifest hashes, exact package versions, trainable parameter counts, review exceptions, and real runtime measurements. Final adapters also contain run metadata so they remain identifiable when copied to Jifan's evaluation server. Check equal optimizer steps for each paired B/C seed. Pilot adapters are for debugging, not full-training results.

## 5. Validation calibration and locked test evaluation

The default score exactly follows the Baseline A handoff: **next-token full-vocabulary P(Yes)**, with the same prompt and reference/candidate order. `--score-mode yes-no` is an optional separate experiment; its thresholds cannot be mixed with raw scores.

Run A on the frozen reviewed validation set:

```bash
python src/eval.py --config configs/common.yaml --condition A --split val \
  --out results/cond_a/val
```

For each trained B/C adapter, fit its own threshold on the **complete** validation set, then carry that artifact to test:

```bash
python src/eval.py --config configs/cond_c.yaml --condition C --split val \
  --adapter outputs/cond_c/seed_0/adapter --out results/cond_c/seed_0/val
python src/eval.py --config configs/cond_c.yaml --condition C --split test \
  --adapter outputs/cond_c/seed_0/adapter \
  --threshold-file results/cond_c/seed_0/val/threshold.json \
  --out results/cond_c/seed_0/test
```

Repeat for B and other seeds, changing condition, config, adapter, and output paths together. For A test use `--condition A` with `--threshold-file results/cond_a/val/threshold.json` and a new test output path. Run the final locked test after settings are finalized.

Artifacts are `scores.csv`, `metrics.json`, and, for a complete val fitting run, `threshold.json`. Threshold selection maximizes val macro-F1; ties prefer the higher threshold. Test requires the artifact and verifies model revision, processor/image/prompt/score settings, dtype/quantization, condition, adapter content hash, and disjoint calibration/test IDs. A test run never searches thresholds. `--limit 3` is a scoring smoke test and produces neither formal metrics nor a calibration artifact.

Metrics include macro-F1, accuracy, positive recall, confusion counts, random/hard FPR, contradiction breakdowns, and fixed-threshold 95% bootstrap intervals resampling whole queries. These per-model intervals do not calculate a paired C-minus-B difference or aggregate seed uncertainty; report paired seed results separately.

## 6. Recompute recorded scores without a GPU

```bash
python src/eval.py --config configs/common.yaml --condition A --split val \
  --scores-csv /path/to/handoff/results/scores.csv \
  --manifest /path/to/handoff/val.jsonl --allow-unverified \
  --out results/baseline_a_recomputed
```

An explicit manifest must match the score rows exactly. The script also enforces configured split image pools, so the handoff must use this experiment's image identities. Offline outputs are marked `scoring_source: offline_csv`; model weights are not loaded. The original handoff's 141 scores reproduce threshold `0.4993768334388733`, macro-F1 `0.8527731711811314`, TP=32/TN=92/FP=2/FN=15, and random/hard FPR each 1/47. This regression checks compatibility; these numbers are not newly trained results.
