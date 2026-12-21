# t5-large DOME experiments: full report (2 – 19 Dec 2026)

Everything run on t5-large for the DOME reproducibility study, in the order it was done, with
all result tables. Code: upstream DOME at git `5f6d2bc` (`~/projects/GR/DOME`), our wrappers in
`model_editing/` (`dome_sequential.py`, `golden_blocks.py`, `eval_saved_rounds.py`,
`edit_vector_stats.py`, `runs/*.sh`). Each run folder has its command (copied script or `run.json`) and
`logs/main.log`.

## 0. Setup shared by all experiments

| | |
|---|---|
| Model | Released, already trained t5-large GR model (`data/output/t5-large-release`), 24 decoder layers, d_ff 4,096 |
| Data | Its own release data (`data/nq320k_release`): 99,739 old docs, 10,000 new docs; test queries dev1 (old docs) 5,939, dev2 (new docs) 1,891 |
| Unedited model | old docs R@1 0.698 / R@10 0.872; new docs 0.000 / 0.004 (100 beams, `runs/dome_upstream_t5large_100docs/eval_before.json`) |
| Edit method | Upstream DOME: (a) layer search by average patching, (b) an edit vector z per docID-token request at the last layer of a 5-layer block, (c) closed-form update of the FFN output weights `wo` of the 5 layers, covariance weight `mom2_update_weight` = 300 |
| Covariance | Computed once per layer on train1 queries (`runs/dome_upstream_t5large_common/stats`) |
| What gets edited | New docs sampled from dev2 (docs that have test queries), seed 0. Edit inputs = doc text + 10 generated pseudo-queries. **Test queries are never used in an edit.** |
| Score | Constrained beam search: R@1 / R@10 on dev2 queries of the edited docs ("new docs") and on all dev1 queries ("old docs") |
| Repeats | **One seed (0) for every run; no variance estimate.** |

The release model uses a different split from our t5-base runs (different new docs, docIDs and test
queries). Compare t5-base and t5-large by trend, not by exact number.

---

## 1. Layer search (stage a)

`scripts/locate_layers.py` on the unedited model picks **layers 6–10**, not the paper's 14–18
(`runs/dome_upstream_t5large_common/layer_effects.json`). The signal is very weak: the largest
probability drop is 0.0013. So the one-shot runs at 100 and 1,000 docs use both windows. All
later runs use 14–18, unless a run varies the layers itself.

## 2. One-shot DOME at 100, 1,000 and 10,000 docs (2 – 5 Dec)

All docs are edited in one update. 100 beams, full dev1 (n = 5,939). Script `runs/dome_upstream_edit.sh`,
queue `runs/t5large_queue.sh` + `runs/t5large_queue_part2.sh`, log `runs/t5large_queue.log`.

| Docs | Layers | New docs R@1 / R@10 | Old docs R@1 / R@10 | Edit requests | Edit vectors on target | Requests correct after update | Time |
|---|---|---|---|---|---|---|---|
| 0 (unedited) | – | 0.000 / 0.004 | 0.698 / 0.872 | – | – | – | – |
| 100 | 14–18 | **0.723 / 0.762** | 0.680 / 0.862 | 3,776 | 98.4% | 100% | 1h46m (both windows + unedited score) |
| 100 | 6–10 | 0.683 / 0.812 | 0.685 / 0.868 | 3,776 | 100% | 100% | |
| 1,000 | 14–18 | 0.360 / 0.557 | 0.647 / 0.856 | 37,852 | 98.4% | 78.0% | 8h15m (both windows) |
| 1,000 | 6–10 | 0.362 / 0.581 | 0.681 / 0.867 | 37,852 | 100% | 77.6% | |
| 10,000 | 14–18 | 0.000 / 0.021 (n = 1,891) | 0.651 / 0.863 | 379,780 | 98.3% | 4.4% | 51.5 h (48.5 h edit vectors) |

- 100 docs reproduces the README (0.723 / 0.762 new, 0.698 → 0.681 old).
- 1,000 docs is far below the paper's "slight decline", and 10,000 docs collapses: the paper's Table 2
  (0.686 / 0.880) is **not reproduced** as one update. The same happened on t5-base (new R@1 0.000 at
  10,000 docs, 3% of requests correct).
- The edit vectors themselves are fine (98% reach their target). What fails is the single weight update
  that has to hold all of them at once.

## 3. `mom2_update_weight` sweep at 1,000 docs (5 Dec)

The cached 1,000-doc edit vectors were reused and only the weight update was redone, layers 14–18
(`runs/mom2_sweep_t5large_1000docs/`, script `runs/mom2_sweep_t5large_1000docs.sh`).

| mom2_update_weight | New docs R@1 | Old docs R@1 | Requests correct |
|---|---|---|---|
| 30 | 0.370 | 0.635 | 78.8% |
| 100 | 0.369 | 0.639 | 78.6% |
| 300 (default) | 0.360 | 0.647 | 78.0% |
| 1,000 | 0.348 | 0.659 | 76.0% |
| 3,000 | 0.305 | 0.669 | 71.1% |

The weight only trades old docs against new docs. New-doc R@1 tops out at about 0.37 (vs 0.723 at
100 docs). So this is a capacity limit of one update, not a tuning problem.

## 4. Full-retraining baseline (7 – 11 Dec)

t5-large trained from scratch on all 109,739 docs (`runs/t5large_full_retrain.sh`). New docs got doc
text + 10 pseudo-queries, the same input as the edits, and no real queries. Training diverged after
epoch 35 (probably bf16; not proven), so the pre-divergence checkpoints are used. 100 beams:

| Checkpoint | Old docs R@1 / R@10 | All new docs R@1 / R@10 | 100-doc subset R@1 / R@10 | 1,000-doc subset R@1 / R@10 |
|---|---|---|---|---|
| epoch 29 | 0.685 / 0.872 | 0.558 / 0.733 | 0.545 / 0.743 | 0.554 / 0.736 |
| epoch 34 | 0.684 / 0.864 | 0.552 / 0.736 | 0.505 / 0.752 | 0.555 / 0.736 |

This is not the paper's "From Scratch" (0.696 / 0.693 R@1), which most likely also used real queries
for the new docs.

## 5. One-shot DOME at 200 – 900 docs, with edit vector sizes (14 – 15 Dec)

The intermediate steps between 100 and 1,000 docs: one update each, layers 14–18, 100 beams. Queue
`runs/t5large_scale_queue.sh`, log `runs/t5large_scale_queue.log`, runs
`runs/dome_upstream_t5large_<N>docs`; edit vector stats by `edit_vector_stats.py`.

Definitions used in this and the later tables:
- **|δ|**: size (L2 norm) of the edit vector δ = z − h, the change asked of the last layer of the block.
- **|δ|/|h|**: that size compared with the layer's normal output h.
- **Share that arrives** (realised): ⟨h_after − h_before, δ⟩ / |δ|², i.e. how much of the asked change the layer really
  makes after the weight update (100% = all of it).
- **Largest weight update**: largest ‖Δwo‖_F over the edited layers.

| Docs | New docs R@1 / R@10 | Old docs R@1 / R@10 | Requests correct | Mean \|δ\| | Share that arrives | Layer 18 weight update | Time |
|---|---|---|---|---|---|---|---|
| 100 | 0.723 / 0.762 | 0.680 / 0.862 | 100% | 1,965 | 93% | 1,190 | – |
| 200 | 0.612 / 0.771 | 0.668 / 0.854 | 100% | 1,957 | 85% | 1,356 | 1h15m |
| 300 | 0.606 / 0.746 | 0.654 / 0.858 | 99.6% | 1,971 | 78% | 1,299 | 2h18m |
| 400 | 0.585 / 0.707 | 0.656 / 0.854 | 98.4% | 1,970 | 71% | 1,225 | 2h16m |
| 500 | 0.549 / 0.680 | 0.653 / 0.854 | 96.0% | 1,962 | 65% | 1,176 | 3h55m |
| 600 | 0.524 / 0.663 | 0.650 / 0.856 | 93.3% | 1,967 | 60% | 1,137 | 3h16m |
| 700 | 0.499 / 0.650 | 0.650 / 0.855 | 89.3% | 1,971 | 55% | 1,105 | 3h49m |
| 800 | 0.452 / 0.615 | 0.650 / 0.855 | 85.5% | 1,973 | 51% | 1,073 | 4h18m |
| 900 | 0.416 / 0.597 | 0.646 / 0.854 | 81.9% | 1,983 | 48% | 1,047 | 4h50m |
| 1,000 | 0.360 / 0.557 | 0.647 / 0.856 | 78.0% | 1,981 | – | 1,020 | (sec. 2) |

The 100-doc time is in the joint run of section 2. Times are wall clock and include the evaluation.

- New-doc R@1 falls steadily: about 0.02 per 100 docs from 200 to 700, about 0.05 per 100 docs after
  that. There is no single breaking point.
- The edit vectors stay the same size (about 1,970). What shrinks is the share that arrives: 93% → 48%. One update
  cannot make all the asked changes at once, so each edit gets only part of its change.
- Old docs lose little (0.680 → 0.647).

## 6. Sequential DOME: 10 rounds × 100 docs

**Shared setup:** `dome_sequential.py`. Each round edits 100 new docs from the seed-0 shuffled dev2 pool;
all runs edit the **same 1,000 docs** (pool positions 0–999). Per-round scores use 10 beams, 1,000
dev1 queries and the dev2 queries of all docs edited so far. The final score uses 100 beams and the full sets
(dev1 n = 5,939, edited docs n = 1,024). "Earlier edits still correct" = request accuracy on the
docs of all earlier rounds.

### 6a. Fixed layers 14–18, with and without covariance refresh (2 – 3 Dec)

Same layers every round. "Refresh" recomputes the covariance on the edited model each round.
Runs `runs/dome_seq_t5large_10x100` and `runs/dome_seq_t5large_10x100_refreshcov`.

| Round | Fixed: new R@1 | Fixed: old R@1 | Fixed: earlier edits correct | Fixed: largest weight update | Refresh: new R@1 | Refresh: old R@1 | Refresh: earlier edits correct | Refresh: largest weight update |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.660 | 0.684 | – | 1,253 | 0.660 | 0.684 | – | 1,253 |
| 2 | 0.581 | 0.670 | 95.7% | 1,563 | 0.581 | 0.673 | 96.5% | 1,475 |
| 3 | 0.518 | 0.638 | 85.7% | 1,933 | 0.515 | 0.641 | 88.7% | 1,704 |
| 4 | 0.336 | 0.531 | 59.3% | 2,511 | 0.343 | 0.585 | 67.2% | 1,959 |
| 5 | 0.059 | 0.190 | 13.8% | 3,716 | 0.142 | 0.362 | 28.1% | 2,523 |
| 6 | 0.000 | 0.000 | 0.1% | 11,566 | 0.011 | 0.068 | 4.2% | 6,041 |
| 7–10 | 0.000 | 0.000 | 0% | up to 1,485,978 | 0.000 | ≤0.007 | ≤0.9% | up to 20,991 |
| **Final (100 beams)** | **0.000 / 0.000** | **0.000 / 0.000** | | | **0.000 / 0.000** | **0.000 / 0.000** | | |
| Total time | 5h57m | | | | 6h55m | | | |

Both collapse in rounds 5–6: the model forgets the old docs too, not just the edits. The weight updates grow
every round, because the same 5 layers are pushed again and again. Refreshing the covariance slows the
collapse down, but does not prevent it. (Same on t5-base: final old R@1 0.000 fixed, 0.012 refreshed.)

### 6b. Layers re-chosen every round (15 – 16 Dec)

Before each round the layer search (section 1) is redone on the current, already edited model (500
train1 queries), with covariance refresh. Run `runs/dome_seq_t5large_10x100_relocate`, script
`runs/t5large_seq_relocate.sh`. Intermediate rounds rescored at 100 beams with `eval_saved_rounds.py`
(`runs/dome_seq_t5large_10x100_relocate_100beams`). A check confirmed that the saved per-round weights
reproduce the final model exactly.

| Round | Layers chosen | New R@1 / R@10 (100 beams) | Old R@1 / R@10 (100 beams) | Earlier edits correct | Largest weight update | Round time |
|---|---|---|---|---|---|---|
| 1 | 6–10 | 0.670 / 0.767 (10 beams) | 0.689 / 0.835 (10 beams) | – | 763 | 16m |
| 2 | 0–4 | 0.581 / 0.739 | 0.676 / 0.860 | 99.5% | 1,078 | 17m |
| 3 | 5–9 | 0.597 / 0.762 | 0.661 / 0.855 | 98.0% | 655 | 20m |
| 4 | 0–4 | 0.575 / 0.741 | 0.654 / 0.845 | 97.1% | 1,118 | 18m |
| 5 | 18–22 | 0.518 / 0.707 | 0.604 / 0.800 | 92.3% | **49,829** | 38m |
| 6 | 16–20 | 0.447 / 0.614 | 0.579 / 0.767 | 87.4% | 5,432 | 40m |
| 7 | 10–14 | 0.467 / 0.622 | 0.563 / 0.751 | 86.2% | 899 | 43m |
| 8 | 9–13 | 0.437 / 0.608 | 0.552 / 0.742 | 84.1% | 875 | 45m |
| 9 | 8–12 | 0.398 / 0.573 | 0.545 / 0.732 | 82.4% | 789 | 45m |
| 10 (final) | 7–11 | **0.397 / 0.546** | **0.528 / 0.711** | 81.0% | 1,371 | 45m |

Time: layer search 23 min + covariance 62 min + editing 3h53m = 5h17m of editing, 5h47m in total
(fixed layers with refresh: 6h26m of editing, 6h55m in total).
- It prevents the collapse. On new docs it ends a bit above one-shot at 1,000 docs (0.397 vs 0.360),
  but old docs drop much more (0.528 vs 0.647).
- The layer search gives a weak, unstable signal. Round 5 picked 18–22, which caused a huge weight update and
  most of the damage to old docs (see section 7: blocks from 16–20 upward are bad).

### 6c. Golden layer blocks (17 Dec)

Like the Golden Layers paper (arXiv 2602.20207), which brute-forces every layer and ranks them by edit
success: every 5-layer block (0–4 … 19–23) gets a one-shot edit of 100 docs on the unedited model, and
the original weights are restored after each block. Script `golden_blocks.py`, run
`runs/golden_blocks_t5large_100docs`, 7h43m in total (covariance for all 24 layers: 11 min).
- **The block choice uses 100 "proxy" docs** (positions 1000–1099 of the same shuffled pool). These are
  disjoint from the 1,000 docs used in all sequential runs, as in the paper's proxy/test split.
- New docs: 102 proxy queries at 100 beams. Old docs: 1,000 dev1 queries at 10 beams.
- Unedited: new 0 / 0, old 0.693 / 0.844.

| Block | Requests correct | New R@1 / R@10 | Old R@1 / R@10 | Largest weight update | Edit time |
|---|---|---|---|---|---|
| 0–4 | 98.5% | 0.559 / 0.745 | 0.674 / 0.830 | 1,449 | 10m |
| 1–5 | 98.9% | 0.588 / 0.775 | 0.683 / 0.834 | 1,060 | 11m |
| 2–6 | 99.2% | 0.618 / 0.814 | 0.676 / 0.836 | 856 | 11m |
| 3–7 | 99.8% | **0.627** / 0.804 | **0.693** / 0.839 | 747 | 12m |
| 4–8 | 100% | 0.618 / 0.814 | 0.686 / 0.839 | 714 | 13m |
| 5–9 | 100% | 0.608 / **0.853** | 0.691 / 0.835 | 702 | 14m |
| 6–10 | 100% | **0.627** / 0.824 | 0.689 / 0.839 | 792 | 16m |
| 7–11 | 100% | 0.598 / 0.794 | 0.682 / 0.834 | 931 | 18m |
| 8–12 | 100% | 0.608 / 0.824 | 0.681 / 0.833 | 969 | 22m |
| 9–13 | 100% | 0.608 / 0.814 | 0.675 / 0.833 | 963 | 26m |
| 10–14 | 100% | 0.618 / 0.804 | 0.677 / 0.832 | 976 | 29m |
| 11–15 | 100% | 0.608 / 0.824 | 0.686 / 0.831 | 1,047 | 30m |
| 12–16 | 100% | 0.578 / 0.794 | 0.688 / 0.829 | 1,072 | 31m |
| 13–17 | 100% | 0.608 / 0.794 | 0.688 / 0.829 | 1,153 | 31m |
| 14–18 (paper) | 100% | 0.569 / 0.784 | 0.682 / 0.831 | 1,228 | 31m |
| 15–19 | 99.8% | 0.569 / 0.784 | 0.672 / 0.827 | 1,391 | 30m |
| 16–20 | 98.6% | 0.490 / 0.725 | 0.684 / 0.826 | 9,807 | 30m |
| 17–21 | 94.0% | 0.392 / 0.667 | 0.670 / 0.818 | 48,769 | 29m |
| 18–22 | 91.8% | 0.353 / 0.608 | 0.645 / 0.787 | 64,676 | 29m |
| 19–23 | 84.3% | 0.275 / 0.578 | 0.633 / 0.777 | 32,663 | 28m |

- There is no single golden block, but a broad **golden range from about 2–6 to 15–19**: all within ~0.06 R@1 of
  each other, with small weight updates.
- From 16–20 onward, edits get clearly worse and the weight updates are 10–50× larger.
- The paper's block 14–18 is inside the golden range but not at the top. The shallow blocks (3–7, 6–10) are
  slightly better *and* 2–3× faster to edit.
- With 102 proxy queries, one query is ~0.01 R@1, so differences inside the golden range are within noise.

### 6d. Rotating through golden blocks (18 – 19 Dec)

A different block every round, chosen from the golden range, with covariance refresh. Three schedules:

- **Low to high**: 4–8, 5–9, … 13–17 (one layer deeper each round; consecutive blocks share 4 of 5 layers).
- **High to low**: 13–17, 12–16, … 4–8 (one layer shallower each round; same overlap).
- **B**: 2–6 → 7–11 → 12–16 → 2–6 → … (three blocks that do not overlap, in turn).

Runs `runs/dome_seq_t5large_10x100_blocks_up`, `..._blocks_B`, `..._blocks_down`; scripts
`runs/t5large_seq_blocks.sh` (low to high) and `runs/t5large_seq_blocks_2.sh` (B, then high to low); log
`runs/t5large_seq_blocks.log`.
- **B and high to low also store the edit vector sizes per round** (`<run>/edit_vectors/roundNNN.json`).
- A first B run was stopped at round 6 and restarted to add that measurement
  (`..._blocks_B_stopped_no_edit_vectors`, not used).

**Low to high: collapsed** (10 beams):

| Round | Block | New R@1 | Old R@1 | Earlier edits correct | Largest weight update |
|---|---|---|---|---|---|
| 1 | 4–8 | 0.660 | 0.684 | – | 677 |
| 2 | 5–9 | 0.645 | 0.671 | 99.1% | 841 |
| 3 | 6–10 | 0.660 | 0.657 | 99.2% | 1,325 |
| 4 | 7–11 | 0.622 | 0.637 | 97.4% | 2,281 |
| 5 | 8–12 | 0.551 | 0.597 | 91.7% | 6,932 |
| 6 | 9–13 | 0.013 | 0.011 | 9.5% | 20,643 |
| 7 | 10–14 | 0.000 | 0.001 | 0.4% | 51,582 |
| 8 | 11–15 | crashed (`torch.linalg.solve`: matrix singular) | | | |

**B (2–6 → 7–11 → 12–16, in turn)**: 4h31m in total. New/old R@1 at 10 beams:

| Round | Block | Mean \|δ\| | \|δ\|/\|h\| | Share that arrives | Edit vectors on target | Largest weight update | New R@1 | Old R@1 | Earlier edits correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2–6 | 328 | 0.48 | 80% | 100% | 825 | 0.650 | 0.686 | – |
| 2 | 7–11 | 638 | 0.30 | 86% | 100% | 866 | 0.621 | 0.678 | 97.6% |
| 3 | 12–16 | 1,287 | 0.83 | 90% | 100% | 1,071 | 0.630 | 0.658 | 98.0% |
| 4 | 2–6 | 284 | 0.35 | 76% | 100% | 780 | 0.610 | 0.648 | 98.2% |
| 5 | 7–11 | 533 | 0.24 | 82% | 100% | 844 | 0.614 | 0.648 | 97.2% |
| 6 | 12–16 | 1,244 | 0.67 | 89% | 100% | 1,177 | 0.573 | 0.626 | 95.8% |
| 7 | 2–6 | 249 | 0.26 | 75% | 100% | 731 | 0.568 | 0.619 | 94.0% |
| 8 | 7–11 | 481 | 0.21 | 79% | 100% | 827 | 0.547 | 0.627 | 93.0% |
| 9 | 12–16 | 1,331 | 0.60 | 89% | 99.9% | 1,311 | 0.508 | 0.597 | 88.7% |
| 10 | 2–6 | 228 | 0.25 | 71% | 100% | 705 | 0.488 | 0.584 | 86.8% |
| **Final (100 beams)** | | | | | | | **0.501 / 0.649** | **0.591 / 0.788** | |

**High to low (13–17 → 4–8)**: 5h20m in total. New/old R@1 at 10 beams:

| Round | Block | Mean \|δ\| | \|δ\|/\|h\| | Share that arrives | Edit vectors on target | Largest weight update | New R@1 | Old R@1 | Earlier edits correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 13–17 | 1,555 | 1.02 | 92% | 99.3% | 1,168 | 0.650 | 0.693 | – |
| 2 | 12–16 | 1,024 | 0.58 | 89% | 99.9% | 944 | 0.616 | 0.685 | 99.4% |
| 3 | 11–15 | 749 | 0.42 | 85% | 100% | 836 | 0.617 | 0.668 | 98.8% |
| 4 | 10–14 | 611 | 0.33 | 83% | 100% | 723 | 0.615 | 0.652 | 97.6% |
| 5 | 9–13 | 480 | 0.24 | 81% | 100% | 652 | 0.600 | 0.642 | 96.8% |
| 6 | 8–12 | 407 | 0.18 | 79% | 100% | 632 | 0.556 | 0.633 | 96.3% |
| 7 | 7–11 | 376 | 0.16 | 78% | 100% | 606 | 0.548 | 0.636 | 95.7% |
| 8 | 6–10 | 329 | 0.16 | 75% | 100% | 547 | 0.523 | 0.625 | 94.3% |
| 9 | 5–9 | 286 | 0.19 | 73% | 100% | 478 | 0.508 | 0.631 | 92.5% |
| 10 | 4–8 | 255 | 0.22 | 73% | 100% | 489 | 0.470 | 0.621 | 90.7% |
| **Final (100 beams)** | | | | | | | **0.473 / 0.651** | **0.618 / 0.822** | |

## 7. Summary table: 1,000 docs, final scores at 100 beams

| Method | New docs R@1 / R@10 | Old docs R@1 / R@10 | Total time | Run |
|---|---|---|---|---|
| Unedited | 0.000 / 0.004 | 0.698 / 0.872 | – | `dome_upstream_t5large_100docs/eval_before.json` |
| Full retraining (epoch 29), 1,000-doc subset | 0.554 / 0.736 | 0.685 / 0.872 | ~4 days training | `t5large_full_retrain` |
| One-shot, layers 14–18 | 0.360 / 0.557 | 0.647 / 0.856 | (8h15m for 2 windows) | `dome_upstream_t5large_1000docs` |
| One-shot, layers 6–10 | 0.362 / 0.581 | 0.681 / 0.867 | | `dome_upstream_t5large_1000docs` |
| 10×100, fixed 14–18 | 0.000 / 0.000 | 0.000 / 0.000 | 5h57m | `dome_seq_t5large_10x100` |
| 10×100, fixed 14–18, covariance refreshed | 0.000 / 0.000 | 0.000 / 0.000 | 6h55m | `dome_seq_t5large_10x100_refreshcov` |
| 10×100, layers re-chosen each round | 0.397 / 0.546 | 0.528 / 0.711 | 5h47m | `dome_seq_t5large_10x100_relocate` |
| 10×100, low to high (4–8 → 13–17) | collapsed round 6, crashed round 8 | | – | `dome_seq_t5large_10x100_blocks_up` |
| **10×100, B (2–6 / 7–11 / 12–16 in turn)** | **0.501** / 0.649 | 0.591 / 0.788 | **4h31m** | `dome_seq_t5large_10x100_blocks_B` |
| **10×100, high to low (13–17 → 4–8)** | 0.473 / **0.651** | **0.618 / 0.822** | 5h20m | `dome_seq_t5large_10x100_blocks_down` |

(The retraining row is on all dev2 queries of the 1,000-doc subset, which are the same docs as the edits; its
training time is approximate.)

## 8. Main findings

1. **DOME reproduces at 100 docs, not at scale.** One update of 100 docs matches the README. At 1,000 docs
   new-doc R@1 drops to 0.36, at 10,000 docs to 0. The `mom2_update_weight` sweep shows this is a
   capacity limit of a single update, not a tuning issue.
2. **Why one update fails: the edits stop arriving.** The edit vectors are the same size at every scale (|δ| ≈ 1,970)
   and reach their target, but the share that the weight update really delivers falls from 93% at 100 docs to 48% at
   900 docs.
3. **Editing in 10 rounds on the same layers is worse than one update.** The same 5 layers are pushed every
   round, the weight updates grow (1,253 → 1.5 million) and the model collapses, old docs included.
   A covariance refresh only delays it.
4. **Moving the edits to other layers prevents the collapse.** Re-chosen layers (0.397), B (0.501) and
   high to low (0.473) all end above one-shot on new docs (0.360).
5. **Which layers matter.** The upstream layer search gives a weak signal (picks 6–10, not 14–18) and, used each round,
   sometimes picks bad blocks (18–22). Brute force over all blocks (Golden Layers style) shows a broad golden
   range of 2–6 to 15–19; blocks from 16–20 upward are clearly worse.
6. **Overlap and direction matter.** Low to high and high to low use the same blocks with the same 4-of-5 overlap,
   only in reverse order. Low to high collapses (weight updates 677 → 51,582); high to low stays stable (1,168 → 489).
   B uses blocks that do not overlap, so each layer rests for two rounds; its weight updates stay below 1,311.
   **Hypothesis, not tested:** going up, each new target is in a layer that hasn't been edited yet, and
   deeper, so the edits grow. Going down, the targets move to shallower layers that need smaller edits
   (|δ| 1,555 → 255).
7. **What remains: forgetting.** In B and high to low, earlier edits slowly fade (to 87% / 91% still correct
   after round 10), and the share that arrives falls when a block is reused (B, 2–6: 80% → 71%).
8. **Cost.** Shallow blocks are 2–3× cheaper to edit (the edit vector search runs through fewer
   layers). B was the fastest 10×100 run (4h31m) and the best on new docs.

## 9. Caveats for the paper

- One seed, one sample of 1,000 docs. Differences of ~0.02–0.03 R@1 between the sequential methods may be
  noise (n = 1,024 queries: one query = 0.001; the golden-block proxy: one query = 0.01).
- Per-round scores in section 6 are at 10 beams with 1,000 dev1 queries. Only the finals (and
  the relocate rescoring) are at 100 beams with the full sets.
- The golden blocks were chosen on proxy docs disjoint from the edited docs, but on one-shot edits of the
  *unedited* model. A block's quality after earlier edits was not measured.
- Edit vector sizes per round exist for B and high to low only. Fixed, refresh, re-chosen and low to high
  only have the weight update sizes (`layers.jsonl`).
- The release model uses its own split; t5-base numbers are not directly comparable.
- Full retraining diverged; the baseline is the epoch 29 checkpoint, without real queries for new docs.

## 10. Not done (yet)

- 100-beam rescoring of the intermediate rounds of B and high to low (`eval_saved_rounds.py`, ~1–2 h each).
- Option C (alternating 3–7 and 6–10) and option A (from the 18 Dec proposal).
- Edit vector measurement added afterwards for the fixed, re-chosen and low-to-high runs.
- More seeds.
- The 2×100 … 9×100 sequential series (asked for only if 10×100 with covariance did much better; it collapsed).
