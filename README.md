# fashion-hardneg-lora

**Do Hard Negatives Help? LoRA Fine-Tuning of a Vision-Language Model for Fashion Product Matching**
ECE 783 Multimodal Project, Duke University. Team: Razim Mammadli, Zhiyuan Su, Jifan Zhang.

## Research question
At a fixed training budget, does adding hard negatives to LoRA fine-tuning improve fashion product matching compared with training on random negatives alone?

## Task
Binary multimodal matching. Input: reference garment image + English modification text + candidate garment image. Output: `Yes` if the candidate satisfies the requested change relative to the reference, else `No`.

## Conditions
| ID | Description |
|----|-------------|
| A | Qwen2.5-VL-3B-Instruct, no fine-tuning, validation-selected threshold |
| B | LoRA (r=16) with random same-category negatives |
| C | Same as B, half of the negatives replaced with reviewed hard negatives (CLIP ViT-B/32 top-20 neighbors) |

Main comparison: **C vs B**. Everything else (positives, class balance, example count, optimizer, LoRA config, image budget, update count) is identical.

## Data
FashionIQ with custom identity-disjoint splits (not official benchmark results). The current fallback is one category, **shirt**, with 300 train / 50 val / 100 test queries before review exclusions. Keep the shared `splits/` files fixed. See `data/README.md`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Training and evaluation

The implementation includes reviewed-data construction, paired B/C manifests, answer-only LoRA training, and a shared A/B/C evaluator. Start with the [server runbook](docs/training.md) for data prerequisites, a measured GPU pilot, and complete commands.

After the reviewed manifests and local JPEGs are ready:

```bash
python src/data/build_train_sets.py --input examples/train.jsonl --out examples \
  --seed 0 --val examples/val.jsonl --split-images-dir splits \
  --images data/fashioniq/images
python src/train_lora.py --config configs/cond_b.yaml --seed 0 --dry-run
python src/train_lora.py --config configs/cond_c.yaml --seed 0 --dry-run
python src/train_lora.py --config configs/cond_b.yaml --seed 0
python src/train_lora.py --config configs/cond_c.yaml --seed 0
python src/eval.py --config configs/cond_b.yaml --condition B --split val \
  --adapter outputs/cond_b/seed_0/adapter --out results/cond_b/seed_0/val
python src/eval.py --config configs/cond_b.yaml --condition B --split test \
  --adapter outputs/cond_b/seed_0/adapter \
  --threshold-file results/cond_b/seed_0/val/threshold.json \
  --out results/cond_b/seed_0/test
```

Default runs reject unverified/pre-label negatives. `--allow-unverified` is an explicit preliminary-data exception and is recorded in artifacts. A dry run checks data and images without loading model weights; it does not measure GPU memory or speed.

## Metrics
Primary: macro-F1, false-positive rate on hard negatives. Also: accuracy, positive recall, random vs hard negative breakdown. Thresholds chosen on validation only. Three paired seeds (0, 1, 2) + query-level bootstrap CIs.

## Team / roles
- Data preparation: Razim
- Training: Zhiyuan
- Evaluation: Jifan
- Negative review and uncertain-case cross-checks: all three

## CPU checks

```bash
python -m pip install PyYAML Pillow
python -m unittest discover -s tests
python -m compileall -q src tests
```

These check data handling, pairing, loss masks, metrics, and CLI behavior. GPU training and memory measurements require the server pilot.

## References
1. Wu et al., Fashion IQ, CVPR 2021.
2. Bai et al., Qwen2.5-VL Technical Report, arXiv:2502.13923.
3. Hu et al., LoRA, ICLR 2022.
4. Radford et al., CLIP, ICML 2021.

