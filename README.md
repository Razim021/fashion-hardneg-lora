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
FashionIQ (custom identity-disjoint splits; not official benchmark results). Target: 1000 train / 150 val / 200 test queries. See `data/README.md`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline (planned)
```bash
python src/data/prepare_fashioniq.py      # download, filter, identity-disjoint splits
python src/data/mine_hard_negs.py         # CLIP top-20 same-category neighbors
python src/data/build_examples.py         # B/C train sets, val/test sets
python src/eval.py --config configs/common.yaml --condition A
python src/train_lora.py --config configs/cond_b.yaml --seed 0
python src/train_lora.py --config configs/cond_c.yaml --seed 0
python src/eval.py --config configs/cond_c.yaml --seed 0
```

## Metrics
Primary: macro-F1, false-positive rate on hard negatives. Also: accuracy, positive recall, random vs hard negative breakdown. Thresholds chosen on validation only. Three paired seeds (0, 1, 2) + query-level bootstrap CIs.

## Team / roles
- Data preparation: TBD
- Training: TBD
- Evaluation: TBD

## References
1. Wu et al., Fashion IQ, CVPR 2021.
2. Bai et al., Qwen2.5-VL Technical Report, arXiv:2502.13923.
3. Hu et al., LoRA, ICLR 2022.
4. Radford et al., CLIP, ICML 2021.
