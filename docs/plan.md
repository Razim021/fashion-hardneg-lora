# ECE 783 Project Plan: Roles & Timeline

**Team:** Razim Mammadli, Zhiyuan Su, Jifan Zhang
**Deadlines:** Midsemester report Nov 23 · Final report Dec 14

## Roles

We keep the proposal's split into data preparation, training and evaluation, with one change: everyone shares the negative review, because hand-checking negatives is the real bottleneck (about 2,000+ candidates).

| Role | Owns | Midsemester report section |
|---|---|---|
| **Data lead: Razim** | FashionIQ download, identity-disjoint splits, CLIP top-20 mining, `build_examples.py`, review sheets, split manifests | Baseline Design (data source, preprocessing, split sizes, no leakage) |
| **Training lead: Zhiyuan** | Lab GPU access, loading Qwen2.5-VL-3B, the two-image memory pilot, `train_lora.py`, configs, running B/C seeds | Next Steps (the B vs C experiment) + model settings |
| **Eval lead: Jifan** | `eval.py`: Yes/No likelihood scoring, picking the threshold on val, macro-F1 / hard-negative FPR / bootstrap CIs, plots, error analysis | Preliminary Results + Literature Review |
| **All three** | Review about ⅓ of negatives each and cross-check each other's uncertain cases (the rubric requires a second reviewer) | Clarity: one person does a final edit pass |

Why this works: the eval lead's scoring code *is* baseline A, and B and C reuse it later. So training and eval can proceed in parallel instead of one waiting on the other.

## Timeline

### Phase 1: Unblock (Nov 4–9)
- **Data:** get FashionIQ images and check how many are actually available, build the splits, run CLIP mining.
- **Training:** confirm a ≥24 GB GPU, then run the two-image pilot to measure memory and speed.
- **Eval:** build the Yes/No scoring for the off-the-shelf model on a few examples.
- **All:** finalize the rubric, then pilot-review 50 queries and time it.
- **Decision on Nov 9:** if reviewing is slow, switch to the fallback scale (300/50/100, one category) right away, not later.

### Phase 2: Baseline (Nov 10–16)
- Review the val set first. It's 150 queries with a random and a hard negative each, and it's all we need for the midsemester report. Then review test.
- Run **baseline A on val**: pick the threshold, then compute macro-F1 and FPR separately on random vs hard negatives.
- **Training:** get the LoRA loop working end-to-end on a small train subset.
- Start reviewing the train set in parallel.

### Phase 3: Midsemester report (Nov 17–22)
- Results table for A on val, plus one specific failure. Likely candidate: much higher FPR on hard negatives than on random ones, broken down by contradiction type (color, sleeve, etc.).
- Next Steps = the B vs C experiment, fully specified (already designed in the configs).
- Literature review: pick a paper about hard negatives rather than FashionIQ, so the connection to the project is specific. For example, Yuksekgonul et al., *When and Why VLMs Behave Like Bags-of-Words* (ICLR 2023), which adds hard negatives in NegCLIP fine-tuning.
- **Submit Nov 22**, leaving a day of buffer.

### Phase 4: Main experiment (Nov 23–Dec 6)
- Finish the train review, then run B and C with seed 0. Run seeds 1–2 only if GPU time allows; otherwise report one seed and label it preliminary.
- Plan around Thanksgiving (Nov 26): start long runs before the break.

### Phase 5: Final report (Dec 7–14)
- Evaluate the locked test set once, compute bootstrap CIs, and analyze 50 error cases.
- Draft by Dec 11, submit Dec 13–14.

## Team rules
- Test manifests are locked once built, and nobody tunes on test.
- Each person works on their own git branch, and the split manifests get committed so all three of us evaluate on identical examples.
- Short weekly sync (e.g., Mon/Thu) with a single go/no-go each week.
