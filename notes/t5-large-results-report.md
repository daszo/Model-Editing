# t5-large DOME experiments: full report (2 – 31 Dec 2026)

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

## 7. Summary table: 1,000 docs, final scores at 100 beams (as of 19 Dec; updated table in section 20)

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

## 10. Not done (as of 19 Dec; sections 11 – 23 cover what was done since)

- 100-beam rescoring of the intermediate rounds of B and high to low (`eval_saved_rounds.py`, ~1–2 h each).
- Option C (alternating 3–7 and 6–10) and option A (from the 18 Dec proposal).
- Edit vector measurement added afterwards for the fixed, re-chosen and low-to-high runs.
- More seeds.
- The 2×100 … 9×100 sequential series (asked for only if 10×100 with covariance did much better; it collapsed).

## 11. Session 21 – 27 Dec: overview

Everything below was run on 21 – 27 Dec 2026, t5-large only, **every retrieval score at 100 beams**
(per-round scores too, unless a row says otherwise). Code is on branch `worktree-todo-runs` of `model_editing`; each queue ran
from a `git archive` export of one commit (`runs/code_todo_2026-12-2*/`, commit in its `CODE_SHA` and in every
`run.json`). Queue log: `runs/t5large_todo_queue.log`; job list: `queues/t5large_todo_jobs.txt`.

| What | Runs | Section |
|---|---|---|
| 100-beam rescoring of the intermediate rounds of B and high to low | `*_blocks_B_100beams`, `*_blocks_down_100beams` | 12 |
| Golden blocks redone, old docs at 100 beams, edit vector sizes per block | `golden_blocks_t5large_100docs_old100beams` | 13 |
| Options A (3–7 / 8–12) and C (3–7 / 6–10) | `dome_seq_t5large_10x100_blocks_{A,C}` | 14 |
| Edit vector sizes for the older runs (replays) | `*_editvec_replay` | 15 |
| Seeds 1 and 2 for one-shot, fixed, B, high to low | `*_seed1`, `*_seed2` | 16 |
| MOSE on the upstream DOME pipeline (rotation, + scale, + translate) | `mose_*` | 17 |
| New DOME commit `e8e8481` (25 Dec): what changed, one-shot 1,000 docs with its config, time vs retraining | `dome_e8e8481_t5large_1000docs_cfg1000` | 18 |
| Sequential editing with the new DOME settings: config every round, and B | `dome_e8e8481_seq_*` | 19 |

Code added this session (all on the branch):
- `mose_upstream.py`: MOSE's rotation as a drop-in for upstream DOME's stage (c), with optional `scale`/`translate` step.
- `dome_sequential.py`: `--update mose`, `--mose_post`, `--no_eval` replay with `--compare_layers` check, `--resume_from`,
  `--then_all`, `--save_every`, `--stop_init_r1`, timing of the first covariance, `DOME_DIR`/`DOME_SHA` to run another DOME
  commit (the 25 Dec commit is exported to `runs/dome_code_e8e8481`).
- `golden_blocks.py`: edit vector sizes per block; batch 4 at > 10 beams.

## 12. B and high to low: intermediate rounds at 100 beams

`eval_saved_rounds.py` on the saved round weights (check passed: saved weights of round 10 = `model_final`). Full dev1
(n = 5,939) and all dev2 queries of the docs edited so far. Round 10 = the run's own final score.

| Round | B new R@1 / R@10 | B old R@1 / R@10 | High→low new R@1 / R@10 | High→low old R@1 / R@10 |
|---|---|---|---|---|
| 1 | 0.650 / 0.777 | 0.686 / 0.864 | 0.650 / 0.786 | 0.683 / 0.865 |
| 2 | 0.626 / 0.759 | 0.675 / 0.860 | 0.616 / 0.729 | 0.672 / 0.861 |
| 3 | 0.634 / 0.762 | 0.663 / 0.850 | 0.617 / 0.739 | 0.664 / 0.855 |
| 4 | 0.612 / 0.746 | 0.654 / 0.846 | 0.617 / 0.723 | 0.653 / 0.846 |
| 5 | 0.622 / 0.752 | 0.649 / 0.839 | 0.602 / 0.719 | 0.643 / 0.841 |
| 6 | 0.578 / 0.725 | 0.632 / 0.826 | 0.560 / 0.705 | 0.635 / 0.839 |
| 7 | 0.573 / 0.726 | 0.629 / 0.822 | 0.558 / 0.698 | 0.633 / 0.831 |
| 8 | 0.552 / 0.706 | 0.619 / 0.813 | 0.525 / 0.692 | 0.625 / 0.826 |
| 9 | 0.520 / 0.667 | 0.598 / 0.799 | 0.509 / 0.670 | 0.621 / 0.824 |
| 10 | 0.501 / 0.649 | 0.591 / 0.788 | 0.473 / 0.651 | 0.618 / 0.822 |

B is ahead on new docs in every round by 0.01–0.03; high to low keeps old docs better from round 6. Both within seed
noise on new docs (section 16).

## 13. Golden blocks with old docs at 100 beams, and edit vector sizes per block

Same protocol as section 6c (100 proxy docs, pool positions 1000–1099; 1,000 dev1 queries for old docs), redone with
old docs at 100 beams; also records the edit vectors of every block. Run `golden_blocks_t5large_100docs_old100beams`, 8.5 h.
Unedited: old R@1 0.693 / R@10 0.866.

| Block | New R@1 / R@10 | Old R@1 / R@10 | Requests correct | Mean \|δ\| | Share that arrives |
|---|---|---|---|---|---|
| 0–4 | 0.559 / 0.745 | 0.674 / 0.854 | 98.5% | 298 | 76% |
| 1–5 | 0.588 / 0.775 | 0.683 / 0.856 | 98.9% | 319 | 79% |
| 2–6 | 0.618 / 0.814 | 0.677 / 0.861 | 99.2% | 340 | 81% |
| 3–7 | 0.627 / 0.804 | 0.693 / 0.858 | 99.8% | 376 | 83% |
| 4–8 | 0.618 / 0.814 | 0.688 / 0.861 | 100% | 418 | 84% |
| 5–9 | 0.608 / 0.853 | 0.691 / 0.856 | 100% | 478 | 84% |
| 6–10 | 0.627 / 0.824 | 0.690 / 0.861 | 100% | 568 | 84% |
| 7–11 | 0.598 / 0.794 | 0.684 / 0.860 | 100% | 665 | 85% |
| 8–12 | 0.608 / 0.824 | 0.682 / 0.866 | 100% | 772 | 87% |
| 9–13 | 0.608 / 0.814 | 0.675 / 0.859 | 100% | 878 | 88% |
| 10–14 | 0.618 / 0.804 | 0.678 / 0.859 | 100% | 997 | 88% |
| 11–15 | 0.608 / 0.824 | 0.686 / 0.855 | 100% | 1,144 | 89% |
| 12–16 | 0.578 / 0.794 | 0.688 / 0.857 | 100% | 1,334 | 90% |
| 13–17 | 0.608 / 0.794 | 0.688 / 0.858 | 100% | 1,591 | 91% |
| 14–18 | 0.569 / 0.784 | 0.682 / 0.859 | 100% | 2,014 | 92% |
| 15–19 | 0.569 / 0.784 | 0.672 / 0.852 | 99.8% | 2,712 | 93% |
| 16–20 | 0.490 / 0.725 | 0.686 / 0.858 | 98.6% | 3,790 | 94% |
| 17–21 | 0.392 / 0.667 | 0.671 / 0.841 | 94.0% | 4,728 | 93% |
| 18–22 | 0.353 / 0.608 | 0.648 / 0.825 | 91.8% | 4,938 | 86% |
| 19–23 | 0.275 / 0.578 | 0.634 / 0.817 | 84.3% | 4,732 | 41% |

- Old-doc R@1 is within 0.003 of the 10-beam numbers (21 blocks incl. unedited); R@10 is 0.02–0.04 higher. The ranking and the golden range
  (2–6 to 15–19) are unchanged.
- |δ| grows with depth (298 → ~4,900); the share that arrives rises from 76% to 94% up to 16–20 and collapses to 41% at 19–23.

## 14. Options A and C (seed 0)

Alternating two blocks, covariance refreshed, 100 beams per round (per-round old docs: fixed 1,000-query dev1 sample; final:
full sets). Runs `dome_seq_t5large_10x100_blocks_A`, `dome_seq_t5large_10x100_blocks_C`.

**A: 3–7 / 8–12**

| Round | New R@1 / R@10 | Old R@1 (sample) | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|
| 1 | 0.680 / 0.777 | 0.685 | – | 726 | 362 | 83% | 100% |
| 2 | 0.640 / 0.759 | 0.681 | 98% | 911 | 739 | 87% | 100% |
| 3 | 0.640 / 0.769 | 0.668 | 99% | 706 | 330 | 81% | 100% |
| 4 | 0.622 / 0.758 | 0.653 | 98% | 1,005 | 771 | 88% | 100% |
| 5 | 0.612 / 0.754 | 0.647 | 98% | 666 | 295 | 79% | 100% |
| 6 | 0.588 / 0.743 | 0.633 | 96% | 1,061 | 751 | 86% | 100% |
| 7 | 0.575 / 0.727 | 0.623 | 95% | 637 | 274 | 78% | 100% |
| 8 | 0.569 / 0.723 | 0.604 | 92% | 1,180 | 810 | 87% | 100% |
| 9 | 0.542 / 0.703 | 0.599 | 89% | 654 | 270 | 76% | 100% |
| 10 | 0.518 / 0.684 | 0.564 | 85% | 1,241 | 835 | 87% | 100% |
| **Final** | **0.518 / 0.684** | **0.566 / 0.778** (full) | | | | | |

**C: 3–7 / 6–10 (blocks share layers 6–7)**

| Round | New R@1 / R@10 | Old R@1 (sample) | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|
| 1 | 0.680 / 0.777 | 0.685 | – | 726 | 362 | 83% | 100% |
| 2 | 0.635 / 0.754 | 0.687 | 98% | 741 | 547 | 85% | 100% |
| 3 | 0.653 / 0.769 | 0.665 | 99% | 708 | 332 | 81% | 100% |
| 4 | 0.620 / 0.743 | 0.645 | 98% | 831 | 579 | 85% | 100% |
| 5 | 0.638 / 0.750 | 0.648 | 97% | 678 | 294 | 80% | 100% |
| 6 | 0.601 / 0.738 | 0.623 | 95% | 891 | 574 | 84% | 100% |
| 7 | 0.589 / 0.726 | 0.599 | 94% | 661 | 281 | 79% | 100% |
| 8 | 0.557 / 0.726 | 0.584 | 90% | 1,016 | 621 | 84% | 100% |
| 9 | 0.545 / 0.709 | 0.588 | 88% | 671 | 275 | 77% | 100% |
| 10 | 0.498 / 0.679 | 0.555 | 82% | 1,050 | 653 | 84% | 100% |
| **Final** | **0.498 / 0.679** | **0.552 / 0.767** (full) | | | | | |

- Neither collapses; both lose earlier edits slowly (A 85%, C 82% kept after 10 rounds) and end below B on old docs.
- Editing time (edit vectors + update + covariance refreshes): A 3h32m, C 3h04m.
## 15. Edit vector sizes for the older runs (replays)

The fixed, refresh, re-chosen and low-to-high runs had no per-round edit vectors. They were replayed with the same settings
and no scoring (`--no_eval`, 10-beam request checks); every replayed round reproduced the original run's weight update sizes
(max relative difference 0.0, metric `replay_check`). Runs `*_editvec_replay`. "Earlier edits correct" = request accuracy on
earlier rounds' requests.

**Fixed 14–18, covariance not refreshed** (`dome_seq_t5large_10x100_editvec_replay`)

| Round | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|
| 1 | – | 1,253 | 1,956 | 93% | 97% |
| 2 | 96% | 1,563 | 2,068 | 92% | 98% |
| 3 | 86% | 1,933 | 2,241 | 92% | 98% |
| 4 | 59% | 2,511 | 2,610 | 92% | 96% |
| 5 | 14% | 3,716 | 3,167 | 93% | 86% |
| 6 | 0% | 11,566 | 4,425 | 94% | 46% |
| 7 | 0% | 56,121 | 4,803 | 101% | 3% |
| 8 | 0% | 194,045 | 4,098 | 100% | 0% |
| 9 | 0% | 488,701 | 2,813 | 103% | 0% |
| 10 | 0% | 1,485,978 | 1,465 | 3% | 0% |

**Fixed 14–18, covariance refreshed** (`dome_seq_t5large_10x100_refreshcov_editvec_replay`)

| Round | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|
| 1 | – | 1,253 | 1,956 | 93% | 97% |
| 2 | 96% | 1,475 | 2,068 | 91% | 98% |
| 3 | 89% | 1,704 | 2,231 | 91% | 98% |
| 4 | 67% | 1,959 | 2,558 | 90% | 96% |
| 5 | 28% | 2,523 | 2,979 | 88% | 90% |
| 6 | 4% | 6,041 | 3,840 | 82% | 66% |
| 7 | 1% | 11,417 | 4,591 | 85% | 26% |
| 8 | 0% | 15,995 | 4,677 | 88% | 9% |
| 9 | 0% | 19,230 | 4,651 | 90% | 4% |
| 10 | 0% | 20,991 | 4,597 | 90% | 1% |

**Layers re-chosen each round** (`dome_seq_t5large_10x100_relocate_editvec_replay`)

| Round | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|
| 1 | – | 763 | 548 | 85% | 100% |
| 2 | 100% | 1,078 | 252 | 74% | 100% |
| 3 | 98% | 655 | 419 | 83% | 100% |
| 4 | 97% | 1,118 | 240 | 73% | 100% |
| 5 | 92% | 49,829 | 4,783 | 86% | 53% |
| 6 | 87% | 5,432 | 2,463 | 89% | 96% |
| 7 | 86% | 899 | 730 | 80% | 100% |
| 8 | 84% | 875 | 600 | 79% | 100% |
| 9 | 82% | 789 | 523 | 78% | 100% |
| 10 | 81% | 1,371 | 457 | 76% | 100% |

**Low to high, 4–8 → 13–17** (`dome_seq_t5large_10x100_blocks_up_editvec_replay`; crashed in round 8 with a singular matrix,
as the original run did)

| Round | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|
| 1 | – | 677 | 402 | 84% | 100% |
| 2 | 99% | 841 | 470 | 83% | 100% |
| 3 | 99% | 1,325 | 572 | 83% | 100% |
| 4 | 97% | 2,281 | 697 | 83% | 100% |
| 5 | 92% | 6,932 | 795 | 82% | 100% |
| 6 | 10% | 20,643 | 1,200 | -3% | 96% |
| 7 | 0% | 51,582 | 2,267 | -53241% | 33% |

- In the collapsing fixed-layer runs the edits keep arriving (82–94%); what fails first is earlier edits (59% / 67% kept at
  round 4), then the edit vectors grow past 4,000 and from round 6 no longer reach their target. Without refresh the weight
  updates explode (1.5 million in round 10).
- Re-chosen layers: the one bad round (5, layers 18–22: |δ| 4,783, update 49,829) explains most of its loss.
- Low to high breaks at once in round 6 (share that arrives 82% → −3%; round 7 is meaningless, |h| has exploded).
## 16. Seeds 1 and 2: the main 1,000-doc comparison

Seeds change which docs are edited (sequential: the seed's shuffled dev2 pool positions 0–999; one-shot: upstream's own
sampling, as for seed 0). Fixed = 14–18 with covariance refresh. All finals at 100 beams.

| Method | New R@1 seeds 0 / 1 / 2 | Mean | New R@10 mean | Old R@1 seeds 0 / 1 / 2 | Mean | Old R@10 mean |
|---|---|---|---|---|---|---|
| One-shot, 14–18 (paper settings) | 0.360 / 0.367 / 0.375 | 0.367 | 0.562 | 0.647 / 0.639 / 0.651 | 0.646 | 0.855 |
| Fixed 14–18, refresh | 0.000 / 0.001 / 0.000 | 0.000 | 0.000 | 0.000 / 0.000 / 0.000 | 0.000 | 0.001 |
| B (2–6 / 7–11 / 12–16) | 0.501 / 0.503 / 0.507 | 0.504 | 0.660 | 0.591 / 0.593 / 0.586 | 0.590 | 0.791 |
| High to low (13–17 → 4–8) | 0.473 / 0.502 / 0.509 | 0.495 | 0.664 | 0.618 / 0.617 / 0.625 | 0.620 | 0.822 |

- The seeds agree closely (spread ≤ 0.04, mostly ≤ 0.015).
- B and high to low beat one-shot with the paper's settings by ~0.13 R@1 on every seed; fixed layers collapse on every seed.
- B vs high to low on new docs is within noise; high to low keeps old docs better on every seed (+0.03).
- One-shot edit vectors, seeds 1 / 2: |δ| 1,985 / 1,970, share that arrives 45% / 45%, requests correct 77.7% / 78.2%
  (`edit_vector_stats.py`).

## 17. MOSE on the upstream DOME pipeline

`mose_upstream.py` replaces only DOME's stage (c), per layer i of L: K = wo inputs of the requests,
R = (s / (L − i))(Z − H), V = W₀K + R, C = preserved-key second moment, λ = preserve_lambda · mom2_update_weight:

- **rotation:** M = W₀(λC + KKᵀ)W₀ᵀ + RKᵀW₀ᵀ = UΣVᵀ, Q = UVᵀ, P = QW₀, W = P.
- **+ scale:** W = diag(d)·P with d = argmin ‖diag(d)PK − V‖² + λ‖diag(d)P − W₀‖²_C (closed form per output dimension).
- **+ translate:** W = P + D, D = (VKᵀ − PKKᵀ)(λC + KKᵀ + εI)⁻¹ (preservation anchored at P). Anchored at W₀ instead,
  the minimiser is exactly DOME's update (W₀ + RKᵀ(λC + KKᵀ)⁻¹) and the rotation drops out.

A rotation keeps ‖Wk‖ fixed, so a target is reachable only if ‖W₀k + r‖ ≈ ‖W₀k‖ ("length ratio" = 1).

| Run | Docs | Settings | New R@1 / R@10 | Old R@1 / R@10 | Arrives | Requests correct | Time (edit vectors + update) |
|---|---|---|---|---|---|---|---|
| MOSE rotation, 10 × 100 sequential | 1,000 | 14–18, λ 300, refresh | 0.016 / 0.095 | 0.658 / 0.852 | 20–26% per round | – | 4h25m + 14m |
| MOSE rotation | 100 | 0–18, s 1.75, λ 7,000 | 0.155 / 0.398 | 0.693 / 0.871 | 20% | 47% | 28m + 5m |
| MOSE + scale | 100 | same | 0.165 / 0.398 | 0.693 / 0.871 | 21% | 48% | 28m + 5m |
| MOSE + translate | 100 | same | 0.757 / 0.854 | 0.666 / 0.858 | 100% | 99% | 28m + 5m |
| MOSE rotation | 1,000 | same | 0.003 / 0.063 | 0.683 / 0.868 | 11% | 10% | 4h46m + 48m |
| MOSE + translate | 1,000 | same | 0.617 / 0.778 | 0.556 / 0.788 | 75% | 96% | 4h45m + 48m |
| MOSE + translate, 10 × 100 sequential | 1,000 | 14–18, λ 300, refresh | 0.000 / 0.000 | 0.000 / 0.001 | 85–93% | – | 5h06m + 15m |

Per layer (rotation only, 0–18): the asked change is small in low layers (≈180 at layer 0) and large at the top (3,356 at 18 with
100 docs). The length ratio is ≈1.0–1.1 in layers 0–12 and 1.66 / 2.57 at layers 17 / 18 (100 docs; 1.80 / 3.08 with 1,000
docs; every request > 5% off at layer 18). The part a rotation cannot do sits in the layers that carry most of the edit.

- **Rotation:** barely edits; it protects old docs only because it barely changes the model.
- **Scale:** d stays at 0.98–1.12; one factor per output dimension also changes old-doc outputs, so preservation pins it near 1.
- **Translate:** works, but the translation is DOME's additive update on the remainder and is larger than the rotation in every
  layer (1,000 docs, layer 3: 2,319 vs 156). One-shot it equals DOME with the new config (0.617 vs 0.610 new; old 0.556 vs
  0.578). Sequentially it collapses in rounds 5–6 with the same weight update sizes as DOME (round 10: 19,286 vs 20,991):

| Round | MOSE+translate new R@1 | old R@1 | earlier edits | largest update | DOME (fixed, refresh) new R@1 (10 beams) | largest update |
|---|---|---|---|---|---|---|
| 1 | 0.650 | 0.670 | – | 1,263 | 0.660 | 1,253 |
| 3 | 0.521 | 0.623 | 88% | 1,778 | 0.515 | 1,704 |
| 5 | 0.161 | 0.436 | 32% | 2,389 | 0.142 | 2,523 |
| 6 | 0.025 | 0.110 | 7% | 5,306 | 0.011 | 6,041 |
| 10 | 0.000 | 0.000 | 0.1% | 19,286 | 0.000 | 20,991 |

Conclusion: MOSE's norm-preserving update cannot add documents here; making it work means adding DOME's update, which brings
DOME's sequential collapse with it. A negative result with a mechanism (unreachable output lengths), not a method.

## 18. New DOME commit `e8e8481` (25 Dec 2026)

Commit "整理DOME编辑配置与评估流程" by zhangzhen-research (co-authored by Claude Code).
**Hash note (28 Dec):** upstream rewrote its history; `e8e8481` is now `272b294` on `origin/main`, with an identical file tree
(checked with `git rev-parse e8e8481^{tree}` = `272b294^{tree}`). Every run tagged `dome_sha e8e8481` ran that code. Two later
commits (`8a822bb`, `c1f98d8`, 28 Dec) only reformat the README results table (the "queries" column dropped; numbers unchanged). Not pulled into `~/projects/GR/DOME`
(still `5f6d2bc`); exported to `runs/dome_code_e8e8481`. `compute_z`, covariance, nethook and utils are unchanged.

**What changed:**
- `update_scale` (new, default 1.5): each layer's residual share is multiplied before solving, i.e. each layer is asked for
  1.5–1.75× its share. Compensates the shrinking share that arrives (section 5).
- Defaults: `mom2_update_weight` 300 → 1,000.
- `configs/dome_{200,300,500,1000}.json`: more layers for more docs (9–18, 5–18, 3–18, 0–18), `update_scale` 1.75,
  `mom2_update_weight` 3,000 / 5,000 / 5,000 / 7,000.
- Evaluation: docs are now sampled among those with a real query in `train2.json`, and scored on one (the first) real
  `train2` query per doc, not on dev2. Our release data has no `train2.json`, so their new `run_dome.py` cannot run on it.
- README results table: old docs only as Hit@10. Stage (c) parallelised over GPUs (encoder outputs cached).
- The README lists `tests/test_parallel_editor.py`, which is not in the commit.

**One-shot, 1,000 docs, `configs/dome_1000.json`** (through `dome_sequential.py --rounds 1 --docs_per_round 1000`; same 1,000
docs as all 10 × 100 runs; our dev2 queries). Run `dome_e8e8481_t5large_1000docs_cfg1000`.

| | New R@1 / R@10 / R@100 | Old R@1 / R@10 | Requests correct | \|δ\| | Arrives |
|---|---|---|---|---|---|
| Their README (train2 queries) | 0.645 / 0.815 / 0.848 | – / 0.813 | – | – | – |
| Ours, new config | **0.610 / 0.774 / 0.829** | **0.578** / 0.806 | 96% | 1,974 | 74% |
| Ours, paper settings (14–18, 3-seed mean) | 0.367 / 0.562 | 0.646 / 0.855 | 78% | 1,980 | 45% |

- **The scaling result reproduces with the new config** (new docs close to their README; old Hit@10 0.806 vs 0.813).
- But (1) the settings are not the paper's (the paper says layers 14–18); (2) the paper's claim of "almost no degradation" on
  the initial docs does not hold at R@1 (0.698 → 0.578; one third of old-doc queries change their top docID), which the README
  hides by reporting Hit@10 only; (3) there is no config for 10,000 docs.
- Weight updates are very large: ‖ΔW‖ is 2.0–2.6× ‖W‖ at layers 0, 3 and 18 (layer 3: 1,643).

**Time vs retraining** (one 3090):

| | Time |
|---|---|
| Covariance, 19 layers (one-time, reusable) | 13 min |
| Edit vectors (layer 18 only) | 4 h 46 min |
| Weight update, 19 layers (~124 s each) | 40 min |
| **DOME new config, editing in total** | **5 h 39 min** |
| Retraining to the epoch-29 checkpoint used as baseline | 58.3 h (10× slower) |
| Retraining, 50 epochs | 91.4 h (16× slower) |

Retraining times from the checkpoint timestamps in `data/output/t5-large-full-retrain/` (start 7 Dec 08:47, epoch 29 9 Dec
19:04, final 11 Dec 04:13). 19 layers add only ~40 min: the edit vectors (one layer) dominate.

## 19. Sequential editing with the new DOME settings

10 × 100, DOME `e8e8481`, `update_scale` 1.75, λ (`mom2_update_weight`) 7,000, covariance refreshed, the same 1,000 docs as
all sequential runs. Code commit `6f9424e` (`runs/code_todo_2026-12-27f`). Per-round old docs: fixed 1,000-query dev1 sample.

**(a) Their config every round (layers 0–18, `configs/dome_1000.json`)**: `dome_e8e8481_seq_t5large_10x100_cfg1000_fixed`.
Crashed in round 10 (`torch.linalg.solve`: singular matrix), so no final score.

| Round | New R@1 / R@10 | Old R@1 (sample) | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|
| 1 | 0.738 / 0.854 | 0.684 | – | 819 | 1,956 | 97% | 97% |
| 2 | 0.665 / 0.813 | 0.659 | 96% | 860 | 2,083 | 98% | 98% |
| 3 | 0.693 / 0.809 | 0.634 | 96% | 872 | 2,258 | 97% | 98% |
| 4 | 0.672 / 0.793 | 0.592 | 94% | 867 | 2,445 | 96% | 96% |
| 5 | 0.602 / 0.740 | 0.535 | 90% | 862 | 2,719 | 95% | 94% |
| 6 | 0.534 / 0.691 | 0.393 | 83% | 13,129 | 3,082 | 92% | 90% |
| 7 | 0.470 / 0.636 | 0.302 | 76% | 2,387 | 3,442 | 90% | 81% |
| 8 | 0.400 / 0.545 | 0.214 | 68% | 3,480 | 3,694 | 87% | 71% |
| 9 | 0.286 / 0.435 | 0.117 | 57% | 2,620 | 3,927 | 86% | 62% |

**(b) B schedule (2–6 → 7–11 → 12–16) with the new settings** (`queues/hp_blocks5_e8e8481cfg.json`):
`dome_e8e8481_seq_t5large_10x100_cfg_blocks_B`.

| Round | New R@1 / R@10 | Old R@1 (sample) | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|
| 1 | 0.553 / 0.738 | 0.694 | – | 488 | 328 | 82% | 100% |
| 2 | 0.571 / 0.749 | 0.684 | 90% | 612 | 637 | 91% | 100% |
| 3 | 0.601 / 0.749 | 0.670 | 93% | 736 | 1,310 | 103% | 100% |
| 4 | 0.558 / 0.731 | 0.665 | 94% | 459 | 307 | 80% | 100% |
| 5 | 0.585 / 0.750 | 0.659 | 93% | 522 | 566 | 86% | 100% |
| 6 | 0.570 / 0.730 | 0.652 | 93% | 690 | 1,259 | 98% | 100% |
| 7 | 0.573 / 0.738 | 0.650 | 94% | 415 | 282 | 80% | 100% |
| 8 | 0.578 / 0.740 | 0.651 | 93% | 527 | 528 | 81% | 100% |
| 9 | 0.572 / 0.736 | 0.640 | 92% | 729 | 1,332 | 100% | 100% |
| 10 | 0.554 / 0.736 | 0.646 | 92% | 419 | 264 | 76% | 100% |

For comparison, old-settings B (section 12, full dev1): new R@1 0.650 → 0.520 at round 9, old 0.686 → 0.598.

- Their settings make a single edit stronger (round 1: 0.738), but on the same layers every round they still collapse, later
  than with the paper's settings (old docs fall from round 4, 0.117 at round 9, crash in round 10).
- Their settings with the B schedule are the most stable sequential run: new docs flat at ~0.55–0.60 after round 1, 92–94% of
  earlier edits kept, old docs 0.646 at round 10, weight updates ≤ 740. Round 1 is weaker than old-settings B (λ 7,000 on 5
  layers). One seed.
- Final (full sets, 100 beams): new 0.554 / 0.736 / R@100 0.788, old 0.642 / 0.844. Against old-settings B (0.501 / 0.649,
  old 0.591 / 0.788) it is better on both; against the new config one-shot (0.610 new, 0.578 old) it gives up 0.056 new-doc
  R@1 for +0.064 old-doc R@1. Its new-doc scores equal the retraining baseline's (0.554 / 0.736; coincidence of two
  different runs on the same 1,000 docs), old docs 0.043 lower. Editing time 4h00m (5h52m including per-round scoring).
## 20. Summary: 1,000 docs, final scores at 100 beams

| Method | New docs R@1 / R@10 | Old docs R@1 / R@10 | Editing time | Run |
|---|---|---|---|---|
| Unedited | 0.000 / 0.004 | 0.698 / 0.872 | – | `dome_upstream_t5large_100docs/eval_before.json` |
| Retraining (epoch 29), 1,000-doc subset | 0.554 / 0.736 | 0.685 / 0.872 | 58.3 h | `t5large_full_retrain` |
| One-shot, paper settings (14–18), 3 seeds | 0.367 / 0.562 | 0.646 / 0.855 | ~4 h | `dome_upstream_t5large_1000docs*` |
| **One-shot, new config (0–18)** | **0.610 / 0.774** | 0.578 / 0.806 | 5h39m | `dome_e8e8481_t5large_1000docs_cfg1000` |
| 10×100 fixed 14–18 (refresh: 3 seeds) | 0.000 / 0.000 | 0.000 / 0.000 | 5h28m (no refresh) / ~6h25m (refresh) | `dome_seq_t5large_10x100*` |
| 10×100 re-chosen layers | 0.397 / 0.546 | 0.528 / 0.711 | 4h54m | `dome_seq_t5large_10x100_relocate` |
| 10×100 B, 3 seeds | 0.504 / 0.660 | 0.590 / 0.791 | ~4h00m | `dome_seq_t5large_10x100_blocks_B*` |
| 10×100 high to low, 3 seeds | 0.495 / 0.664 | **0.620 / 0.822** | ~4h45m | `dome_seq_t5large_10x100_blocks_down*` |
| 10×100 A (3–7 / 8–12) | 0.518 / 0.684 | 0.566 / 0.778 | 3h32m | `dome_seq_t5large_10x100_blocks_A` |
| 10×100 C (3–7 / 6–10) | 0.498 / 0.679 | 0.552 / 0.767 | 3h04m | `dome_seq_t5large_10x100_blocks_C` |
| 10×100 new config every round | crashed round 10 (round 9: 0.286 new / 0.117 old R@1) | | ~7h20m to round 9 | `dome_e8e8481_seq_t5large_10x100_cfg1000_fixed` |
| 10×100 B with new settings | **0.554 / 0.736** | **0.642 / 0.844** | 4h00m | `dome_e8e8481_seq_t5large_10x100_cfg_blocks_B` |
| 10×100 overlap 3–7 / 7–11 / 11–15, new settings | 0.568 / 0.750 | 0.635 / 0.844 | 3h53m | `dome_e8e8481_seq_t5large_10x100_cfg_overlap_3_7_11` |
| 10×100 B reversed (12–16 / 7–11 / 2–6), new settings | 0.553 / 0.736 | 0.638 / 0.843 | 4h18m | `dome_e8e8481_seq_t5large_10x100_cfg_blocks_B_reversed` |
| 10×100 overlap 2–6 / 6–10 / 10–14 / 14–18, new settings | 0.549 / 0.734 | 0.629 / 0.842 | 4h36m | `dome_e8e8481_seq_t5large_10x100_cfg_overlap_2_6_10_14` |
| 10×100 B, λ 7,000, scale 1.0 | 0.417 / 0.635 | 0.672 / 0.861 | 3h58m | `dome_e8e8481_seq_t5large_10x100_blocks_B_mom7000_scale1.0` |
| 10×100 fixed 14–18, λ 7,000, scale 1.0 | 0.448 / 0.648 | 0.657 / 0.854 | 5h56m | `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.0` |
| 10×100 fixed 14–18, λ 7,000, scale 1.75 | 0.420 / 0.603 | 0.609 / 0.806 | 6h00m | `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.75` |
| 10×100 fixed 14–18, λ 300, scale 1.75 | 0.000 / 0.000 | 0.000 / 0.000 | 6h28m | `dome_e8e8481_seq_t5large_10x100_L14-18_mom300_scale1.75` |
| 10×100 fixed 14–18, λ 400,000, scale 1.0 (paper's Eq. 8) | 0.000 / 0.013 | 0.696 / 0.873 | 5h55m | `dome_e8e8481_seq_t5large_10x100_L14-18_mom400000_scale1.0` |
| 10×100 fixed 0–18, λ 5,000, scale 1.75 | crashed round 7; after round 6 (600 docs, n = 611): 0.426 / 0.576 | 0.221 / 0.377 | 4h14m to round 6 | `dome_e8e8481_seq_t5large_10x100_cfg_L0-18_mom5000` |
| MOSE rotation, one-shot 0–18 / 10×100 14–18 | 0.003 / 0.063 · 0.016 / 0.095 | 0.683 / 0.868 · 0.658 / 0.852 | | `mose_*` |
| MOSE + translate, one-shot 0–18 / 10×100 14–18 | 0.617 / 0.778 · 0.000 / 0.000 | 0.556 / 0.788 · 0.000 / 0.001 | | `mose_*translate*` |

Editing time = edit vectors + weight update + covariance refreshes, without retrieval scoring.

## 21. Main findings (updated 31 Dec)

1. **DOME reproduces at 100 docs; at 1,000 docs only with the new 25 Dec config.** With the paper's settings (14–18), 1,000
   docs gets 0.367 R@1 on 3 seeds and 10,000 docs collapses. With `configs/dome_1000.json` (0–18, update_scale 1.75, λ 7,000)
   new docs reach 0.610, close to the new README, but old docs lose 0.12 R@1, contradicting the paper's "almost no
   degradation" (which the README shows only at Hit@10). No config exists for 10,000 docs.
2. **Mechanism:** edit vectors stay the same size (|δ| ≈ 1,970) but the share that arrives falls with more docs (93% at 100 docs → 48% at 900, 45% at 1,000).
   The new `update_scale` overshoots to compensate (74% arrives) and the wider layer range adds capacity, at the cost of weight
   updates 2× the size of the weights.
3. **Editing the same layers every round collapses in some settings, not all** (corrected 31 Dec, section 27). It collapses on
   14–18 with λ 300 (paper's settings: rounds 5–6, 3 seeds; with scale 1.75: round 3) and on 0–18 with scale 1.75 (λ 5,000
   crashes in round 7, λ 7,000 in round 10). On 14–18 with λ 7,000 it does **not** collapse within 10 rounds, at scale 1.0 or
   1.75 (one seed), but it loses earlier edits steadily (86% and 76% still correct).
4. **Moving the edits between layer blocks keeps more when edits overshoot** (section 27). At λ 7,000 / 1.75, four block
   schedules end at 0.549–0.568 new / 0.629–0.642 old R@1 against 0.420 / 0.609 for fixed 14–18. Order and one shared layer
   make no measurable difference. At scale 1.0 the schedule does not help new docs (B 0.417 vs fixed 0.448). With the paper's
   settings, where fixed 14–18 collapses, B and high to low do not, and they beat one-shot by ~0.13 R@1 on 3 seeds.
5. **Golden range** of 2–6 to 15–19 (unchanged at 100 beams); top blocks are bad; direction matters (low to high collapses,
   high to low does not).
6. **MOSE does not transfer:** a rotation cannot make the outputs longer that new docs need (length ratio up to 3 at the top
   layers); adding a translation turns it into DOME, including DOME's collapse.
7. **Cost:** editing 1,000 docs takes 3–6 h vs 58–91 h retraining (10–16×); edit vectors dominate, shallow blocks are cheapest.

## 22. Caveats (updated)

- Sequential results with the new settings, A, C, the golden blocks and all MOSE runs: one seed. Seeds 1 and 2 of B and
  fixed 14–18 at λ 7,000 / 1.75 have been running since 31 Dec (section 27).
- Size of noise: section 27a. Two single-seed runs can differ by about 0.033 (new) and 0.013 (old) R@1 by chance.
- New-doc scores at 100 docs rest on ~100 queries (one query = 0.01).
- Per-round old-doc scores in new runs use a fixed 1,000-query dev1 sample; finals use all 5,939.
- The new-config one-shot is scored on dev2 queries; their README on one train2 query per doc. Close but not the same test set.
- The one-shot runs with paper settings pick their own 1,000 docs (upstream sampling); the sequential runs and the new-config
  one-shot share the same 1,000 docs.
- Full retraining diverged after epoch 35; the baseline is the epoch-29 checkpoint, trained without real queries for new docs.

## 23. Running and not done (27 Dec; superseded by section 26)

Queued after run (b) (`queues/t5large_todo_jobs.txt`, section 11 of the job list), new settings, 5-layer blocks:
- B continued from (b) round 10, 100 docs per round, until 10,000 docs (100 rounds) or until it breaks (singular solve, or
  old-doc R@1 < 0.10). Rounds 11+ add the remaining new docs, most of which have no dev2 test queries.
- 10 × 100 with blocks sharing one layer: 2–6 / 6–10 / 10–14 / 14–18, and 3–7 / 7–11 / 11–15.
- 10 × 100 B reversed: 12–16 / 7–11 / 2–6.

Not done: DOME with the new config's layers 0–18 at 100 docs (the direct baseline for MOSE + translate at 100 docs);
their 200 / 300 / 500 configs; seeds for the new-settings runs; the 2×100 … 9×100 series.

## 24. B with the new settings beyond 1,000 docs (stopped at 5,000 docs by request)

Run `dome_e8e8481_seq_t5large_cfg_blocks_B_to10000` (code `1718398`): continues
`dome_e8e8481_seq_t5large_10x100_cfg_blocks_B` from its round-10 weights (`--resume_from`), same B schedule and settings,
100 docs per round. Planned to 100 rounds (10,000 docs); **stopped by request after round 50** (5,000 docs), weights saved as
`round_weights/round050.pt`. Full-set 100-beam scores of round 50: run `dome_e8e8481_seq_t5large_cfg_blocks_B_to10000_round50_full`
(`eval_saved_rounds.py --skip_final_check`).

**Final after 50 rounds (5,000 docs), full sets, 100 beams: new 0.226 / 0.398 (n = 1,410), old 0.486 / 0.704 (n = 5,939).**

### 24a. Per round

New docs: all dev2 queries of the docs edited so far (100 beams). Old docs: fixed 1,000-query dev1 sample. "Earlier edits
correct": request accuracy on the requests of rounds 11 onward only (limitation 2). Rounds 1–10: section 19 (b).

| Round | Docs edited | New R@1 / R@10 | Old R@1 | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|
| 11 | 1,100 | 0.549 / 0.728 | 0.636 | – | 462 | 488 | 79% | 100% |
| 15 | 1,500 | 0.512 / 0.689 | 0.633 | 93% | 684 | 1,199 | 94% | 100% |
| 20 | 2,000 | 0.452 / 0.643 | 0.601 | 92% | 1,449 | 391 | 70% | 100% |
| 25 | 2,500 | 0.389 / 0.586 | 0.577 | 87% | 337 | 223 | 65% | 100% |
| 30 | 3,000 | 0.342 / 0.554 | 0.558 | 83% | 725 | 1,268 | 89% | 100% |
| 35 | 3,500 | 0.314 / 0.531 | 0.543 | 81% | 379 | 357 | 68% | 100% |
| 40 | 4,000 | 0.272 / 0.460 | 0.514 | 76% | 285 | 205 | 57% | 100% |
| 41 | 4,100 | 0.272 / 0.458 | 0.511 | 76% | 382 | 342 | 67% | 100% |
| 45 | 4,500 | 0.237 / 0.423 | 0.484 | 71% | 747 | 1,367 | 85% | 100% |
| 50 | 5,000 | 0.226 / 0.398 | 0.468 | 68% | 384 | 332 | 63% | 100% |

- No collapse: weight updates stay below 1,500, edit vectors still reach their target, and the newest round's docs are
  learned (newest-batch R@10 ~0.7–0.9, on 6–16 queries).
- What declines is everything edited earlier: new-doc R@1 −0.007 per round, old-doc R@1 −0.004 per round.
- The share that arrives falls on blocks 2–6 and 7–11 from round 20 on (57–70%), and falls more slowly on 12–16 (94% at round 15, 85% at round 45).

### 24b. How long a learned doc stays learned (rounds 1–50)

`retention_after_edit.py runs/dome_e8e8481_seq_t5large_10x100_cfg_blocks_B runs/dome_e8e8481_seq_t5large_cfg_blocks_B_to10000`
(code `46ddfd0`; rounds 1–10 from run (b), 11+ from the continuation; no GPU). Per new-doc test query: right in the round its
doc was edited, and still right N rounds later.

| | R@1 | R@10 |
|---|---|---|
| Right right after the edit | 59.6% (840 / 1,410) | 74.7% (1,053 / 1,410) |
| … still right 1 round later | 95.6% | 98.0% |
| 2 rounds later | 92.8% | 96.6% |
| 5 rounds later | 86.8% | 92.2% |
| 10 rounds later | 75.9% | 86.7% |
| 20 rounds later | 58.3% | 72.9% |
| 30 rounds later | 42.9% | 62.3% |
| 40 rounds later (n = 625 / 789) | 34.1% | 50.3% |

At round 50, still right (R@1) by edit round: 1–10: 0.30 (n = 625), 11–20: 0.27 (n = 56), 21–30: 0.45 (n = 55), 31–40: 0.58
(n = 53), 41–50: 0.94 (n = 51).

- About 40% of the new-doc queries are never right (R@1) even right after their edit; of those that are, ~2–3% are lost per
  round, steadily (half after ~25 rounds). The pooled new-doc score falls mainly through this forgetting.
- Plausible cause (not tested): the covariance only protects old docs (`train1`), not the new docs of earlier rounds (sec. 25).

### Limitations of this run (to fix later)

1. **Uneven weighting of the new-doc score.** Only 1,847 new docs have dev2 test queries. Rounds 1–10 use 1,000 of them
   (1,024 queries); from round 11 (`--then_all`) the rest of the pool is mixed with the 8,153 new docs that have no test
   queries, so each later round adds only ~10 scored queries. The "all docs so far" new-doc score is therefore ~80% the
   survival of the first 1,000 docs, and the newest-batch score rests on 6–16 queries (±0.15). Fix later: score later rounds
   on docs with test queries only (e.g. reserve the remaining 847 dev2 docs evenly over the rounds, or use pseudo-query
   held-out checks for docs without dev2 queries), or report the score per edit-round group (as in 24b) rather than pooled.
2. **No check of earlier edits for rounds 1–10.** A resumed run only re-checks the edit requests of its own rounds (11+);
   "earlier edits correct" in this run therefore excludes rounds 1–10. Fix later: rebuild the requests of the source run's
   rounds on resume.
3. **Retention after editing is measured only on test queries that were right right after their edit** (24b): it shows how
   long a learned doc stays learned, not why the other ~40% were never learned. It also comes from the per-round scoring of
   this one sequence (one seed) and inherits limitation 1 for docs edited after round 10 (n ≈ 40–60 per 10-round group).
   Fix later: the same measurement on more seeds and on the other schedules (A, C, high to low, the new overlap runs), which
   all log per-query ranks every round (`retention_after_edit.py <run dirs>`).

## 25. Paper vs code vs our results (for the reproducibility discussion, 28 Dec)

Paper: `notes/paper.md` (line numbers below). Code: upstream `272b294` (= `e8e8481`, identical tree) and `5f6d2bc`.

| # | Paper | Code / README | Ours (t5-large, 100 beams) |
|---|---|---|---|
| 1 | New docs = 10% of the corpus (l. 617), DOME new R@1 0.686, old 0.696 → 0.692 (Tables 2–3) | README up to 1,000 docs: new Hit@1 0.645 / @10 0.815 / @100 0.848, old only as Hit@10 (0.813) | Paper settings: 1,000 docs 0.367 (3 seeds), 10,000 collapses. `dome_1000.json`: 0.610 / 0.774 / 0.829, old R@1 0.698 → 0.578, R@10 0.806 |
| 2 | Layers 14–18 (l. 633) | Per-size configs: 14–18, 9–18, 5–18, 3–18, 0–18 | 14–18 works at 100 docs only |
| 3 | Eq. (7)–(8) (l. 327–336): old keys enter as the full K₀K₀ᵀ, no weight | Averaged covariance × `mom2_update_weight` (300 → 1,000 default; 3,000–7,000 in configs) | Literal Eq. (8) ≈ weight 400,000 (the 400,000 covariance positions); queued (sec. 26) |
| 4 | No overshoot | `update_scale` 1.75 (new 25 Dec; default 1.5) | Lifts the share that arrives at 1,000 docs from 45% to 74% |
| 5 | New-doc test queries | README: one real `train2` query per edited doc | Release data has no `train2.json`; we use dev2 |
| 6 | "From Scratch" new R@1 0.693 | not in the repo | Ours 0.554 (epoch 29; new docs only with pseudo-queries, diverged after epoch 35): a same-information baseline, not the paper's upper bound |
| 7 | 4 A100s, TPD 2.14 s per doc | README: 8 GPUs | 1,000 docs in 5h39m on one 3090 (~20 s per doc) |
| 8 | – | README lists `tests/test_parallel_editor.py` | not in the repo |

Our README comparison at the README's metrics: 100 docs default, theirs 0.862 old Hit@10 / 0.720 / 0.790 / 0.850 new, ours
0.862 / 0.723 / 0.762 / 0.871 (`runs/dome_upstream_t5large_100docs/edit_L14-18/eval.json`); 1,000 docs: row 1. The README
reproduces closely; the paper's 10% result does not, and no released config covers it. The 200 / 300 / 500 configs are unrun.

## 26. Queued experiments (28 Dec) and why (all finished 31 Dec; results in section 27)

Queue `runs/code_todo_2026-12-28h` (code `46ddfd0`), started automatically when `…_B_to10000` stops after round 50
(~17:45 UTC 28 Dec). All: DOME `e8e8481`, 10 × 100 on the same 1,000 docs as all sequential runs, covariance refreshed every
round, 100 beams, edit vectors and per-layer weight updates logged; forgetting curves afterwards with `retention_after_edit.py`.

| Order | Run | Layers | λ | update_scale | Question |
|---|---|---|---|---|---|
| 1 | `dome_e8e8481_seq_t5large_10x100_cfg_L0-18_mom5000` | 0–18 fixed | 5,000 | 1.75 | Their 1,000-doc config with weaker preservation: does (a)'s collapse (λ 7,000) come earlier or later? |
| 2 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.0` | 14–18 fixed | 7,000 | 1.0 | Does stronger preservation alone stop the fixed-layer collapse? |
| 3 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom300_scale1.75` | 14–18 fixed | 300 | 1.75 | Does the overshoot alone change it? |
| 4 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.75` | 14–18 fixed | 7,000 | 1.75 | Both, on the paper's layers |
| 5 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom400000_scale1.0` | 14–18 fixed | 400,000 | 1.0 | The paper's Eq. (8) as written |
| 6 | `dome_e8e8481_seq_t5large_cfg_blocks_B_to10000_round50_full` | – | – | – | Full-set 100-beam scores of round 50 of sec. 24 |
| 7 | `dome_e8e8481_seq_t5large_10x100_cfg_overlap_2_6_10_14` | 2–6 / 6–10 / 10–14 / 14–18 | 7,000 | 1.75 | Blocks sharing one layer |
| 8 | `dome_e8e8481_seq_t5large_10x100_cfg_overlap_3_7_11` | 3–7 / 7–11 / 11–15 | 7,000 | 1.75 | Same, three blocks |
| 9 | `dome_e8e8481_seq_t5large_10x100_cfg_blocks_B_reversed` | 12–16 / 7–11 / 2–6 | 7,000 | 1.75 | B in the other order |

Runs 2–5 are a sensitivity check of the main sequential claim (same layers every round collapse; moving between blocks does
not). Until now λ, update_scale and the layers changed together (14–18 / 300 / 1.0 collapses in rounds 5–6; 0–18 / 7,000 / 1.75
declines from round 4 and crashes in round 10; B is stable at 300 / 1.0 and at 7,000 / 1.75). Reading, fixed in advance:
- if a fixed-14–18 run stays stable and matches B (new R@1 ≥ ~0.50 after 10 rounds, no collapse), the collapse was a
  preservation/scale problem, and the block schedule matters less than claimed;
- if they still collapse or learn little, the layer reuse is the cause.
All four are reported whatever the outcome; none is used to pick settings. One seed: differences below ~0.03 are noise.
Expected: 1 ends ~02:00 29 Dec; 2–5 ~6 h each, done ~02:00 31 Dec; then 6–9.

## 27. Results of the section 26 runs, and how large noise is (31 Dec)

All runs in section 26 finished; the B run at scale 1.0 was added on 29 Dec by request. Queue code `5aa276e`; DOME `e8e8481`;
command and SHA in each `runs/<run>/run.json`, log in `runs/<run>/logs/main.log`. 10 × 100 on the same 1,000 docs, covariance
refreshed, seed 0, 100 beams. Final scores: section 20.

### 27a. How large a difference has to be

`.venv/bin/python paired_noise.py` (no GPU). The ~0.03 in section 26 was a rule of thumb; this measures it.

| Source of noise | New R@1 | Old R@1 |
|---|---|---|
| Which test queries: 95% half-width of a paired difference between two runs | ±0.020 – 0.030 (n = 1,024) | ±0.016 – 0.023 (1,000-query sample) |
| Seed: pooled sd over seeds 0 / 1 / 2 of one-shot, B and high to low (paper settings) | 0.012 | 0.005 |
| **Seed: difference two single-seed runs can show by chance (95%)** | **0.033** | **0.013** (full set) |

- 0.03 is about right for new docs and too large for old docs, where the full set (n = 5,939) resolves ~0.013.
- Limits: the seed estimate has 6 degrees of freedom and comes from the paper-settings runs, not these. A seed changes which
  docs are edited, so runs that share a seed may differ by less than this.

### 27b. Layers × overshoot at λ 7,000 (new / old R@1, full sets)

| | Scale 1.0 | Scale 1.75 |
|---|---|---|
| Fixed 14–18 | 0.448 / 0.657 | 0.420 / 0.609 |
| B | 0.417 / 0.672 | **0.554 / 0.642** |

- **Scale 1.75:** B − fixed = +0.134 new (paired 95% interval +0.104 to +0.163), +0.034 old. Both exceed 27a.
- **Scale 1.0:** B − fixed = −0.031 new (−0.058 to −0.005: above query noise, just inside seed noise), +0.014 old (borderline).
- **Overshoot helps B on new docs (+0.137) and costs it 0.029 on old docs.** On fixed 14–18 it raises round 1 (0.621 vs 0.515)
  but ends lower on both (−0.028 new, within seed noise; −0.049 old), with fewer earlier edits correct (76% vs 86%).

### 27c. Block schedules at λ 7,000 / 1.75

| Schedule | New R@1 / R@10 | Old R@1 / R@10 | Earlier edits correct | Right after the edit (R@1) | Still right 5 rounds later |
|---|---|---|---|---|---|
| Overlap 3–7 / 7–11 / 11–15 | 0.568 / 0.750 | 0.635 / 0.844 | 93% | 64.5% | 89% |
| B 2–6 / 7–11 / 12–16 | 0.554 / 0.736 | 0.642 / 0.844 | 92% | 61.0% | 86% |
| B reversed 12–16 / 7–11 / 2–6 | 0.553 / 0.736 | 0.638 / 0.843 | 91% | 61.7% | 88% |
| Overlap 2–6 / 6–10 / 10–14 / 14–18 | 0.549 / 0.734 | 0.629 / 0.842 | 91% | 60.4% | 85% |
| Fixed 14–18 | 0.420 / 0.603 | 0.609 / 0.806 | 76% | 63.6% | 65% |

(Last two columns: `retention_after_edit.py runs/<run> --k 1 --ages 1 2 5 9`.)

- The four schedules differ by at most 0.020 (new) and 0.013 (old) R@1: no winner can be named from one seed.
- All four beat fixed 14–18 by 0.129–0.148 new and 0.020–0.034 old. Fixed 14–18 learns as many docs right after the edit; it
  loses them faster.

### 27d. Reading against the rule set in section 26

- λ 7,000 on 14–18 does not collapse, at either scale, while λ 300 does at both: on these layers the collapse was a
  **preservation** problem. "Same layers every round collapses" is too strong.
- Neither fixed 14–18 run reaches ~0.50 new R@1, so neither "matches B" (0.554): the first branch of the rule is only half
  met. Layer reuse costs retention, not stability, at this λ. The rule did not foresee this in-between outcome.
- λ alone is not enough on every layer range: 0–18 with scale 1.75 breaks at λ 5,000 (round 7) and at λ 7,000 (round 10).
  Scale 1.0 on 0–18 was not run.
- The paper's Eq. (8) read literally (λ = 400,000) leaves old docs intact and adds nothing: ~6% of each requested change
  arrives and 1–2% of edit requests are correct.
- Scope: 10 rounds, one seed. 14–18 is the only fixed 5-layer block tested at λ 7,000.

### 27e. Running since 31 Dec 09:14 UTC (by request)

Seeds 1 and 2 of the main comparison at λ 7,000 / 1.75, same queue code: `dome_e8e8481_seq_t5large_10x100_cfg_blocks_B_seed{1,2}`
and `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.75_seed{1,2}`. No results yet.

### 27f. Per round

"New edits correct" = requests of this round's docs right after the update. B at 7,000 / 1.75: section 19 (b).

**Overlap 3–7 / 7–11 / 11–15, 7,000 / 1.75**: `dome_e8e8481_seq_t5large_10x100_cfg_overlap_3_7_11`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3–7 | 0.650 / 0.786 | 0.693 | 95% | – | 442 | 362 | 88% | 100% |
| 2 | 7–11 | 0.611 / 0.764 | 0.685 | 98% | 94% | 609 | 640 | 92% | 100% |
| 3 | 11–15 | 0.627 / 0.776 | 0.683 | 99% | 95% | 724 | 1,124 | 98% | 100% |
| 4 | 3–7 | 0.610 / 0.758 | 0.671 | 96% | 96% | 394 | 337 | 83% | 100% |
| 5 | 7–11 | 0.620 / 0.762 | 0.661 | 98% | 95% | 537 | 575 | 87% | 100% |
| 6 | 11–15 | 0.601 / 0.746 | 0.655 | 99% | 95% | 678 | 1,077 | 94% | 100% |
| 7 | 3–7 | 0.608 / 0.761 | 0.646 | 96% | 95% | 371 | 302 | 82% | 100% |
| 8 | 7–11 | 0.598 / 0.766 | 0.644 | 98% | 94% | 536 | 540 | 83% | 100% |
| 9 | 11–15 | 0.578 / 0.750 | 0.639 | 99% | 94% | 716 | 1,134 | 96% | 100% |
| 10 | 3–7 | 0.568 / 0.750 | 0.629 | 95% | 93% | 336 | 285 | 79% | 100% |

**Overlap 2–6 / 6–10 / 10–14 / 14–18, 7,000 / 1.75**: `dome_e8e8481_seq_t5large_10x100_cfg_overlap_2_6_10_14`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2–6 | 0.553 / 0.738 | 0.694 | 91% | – | 488 | 328 | 82% | 100% |
| 2 | 6–10 | 0.586 / 0.754 | 0.686 | 98% | 90% | 536 | 544 | 87% | 100% |
| 3 | 10–14 | 0.611 / 0.759 | 0.676 | 99% | 93% | 671 | 970 | 96% | 100% |
| 4 | 14–18 | 0.593 / 0.751 | 0.669 | 100% | 93% | 830 | 2,037 | 104% | 98% |
| 5 | 2–6 | 0.587 / 0.742 | 0.673 | 92% | 94% | 429 | 283 | 78% | 100% |
| 6 | 6–10 | 0.573 / 0.732 | 0.663 | 97% | 93% | 449 | 447 | 78% | 100% |
| 7 | 10–14 | 0.579 / 0.729 | 0.652 | 99% | 92% | 564 | 823 | 89% | 100% |
| 8 | 14–18 | 0.574 / 0.751 | 0.655 | 99% | 92% | 850 | 1,998 | 98% | 98% |
| 9 | 2–6 | 0.555 / 0.737 | 0.647 | 91% | 92% | 388 | 270 | 72% | 100% |
| 10 | 6–10 | 0.549 / 0.734 | 0.637 | 97% | 91% | 454 | 420 | 77% | 100% |

**B reversed, 7,000 / 1.75**: `dome_e8e8481_seq_t5large_10x100_cfg_blocks_B_reversed`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 12–16 | 0.680 / 0.796 | 0.690 | 100% | – | 724 | 1,310 | 104% | 100% |
| 2 | 7–11 | 0.635 / 0.759 | 0.682 | 98% | 99% | 522 | 568 | 85% | 100% |
| 3 | 2–6 | 0.611 / 0.762 | 0.676 | 93% | 98% | 456 | 308 | 82% | 100% |
| 4 | 12–16 | 0.598 / 0.756 | 0.665 | 100% | 95% | 725 | 1,336 | 101% | 100% |
| 5 | 7–11 | 0.606 / 0.766 | 0.661 | 98% | 95% | 477 | 513 | 82% | 100% |
| 6 | 2–6 | 0.579 / 0.750 | 0.651 | 90% | 95% | 408 | 282 | 74% | 100% |
| 7 | 12–16 | 0.586 / 0.755 | 0.651 | 100% | 93% | 725 | 1,325 | 100% | 100% |
| 8 | 7–11 | 0.592 / 0.758 | 0.649 | 98% | 94% | 456 | 488 | 79% | 100% |
| 9 | 2–6 | 0.565 / 0.754 | 0.645 | 91% | 93% | 376 | 273 | 73% | 100% |
| 10 | 12–16 | 0.553 / 0.736 | 0.638 | 100% | 91% | 728 | 1,326 | 100% | 100% |

**B, 7,000 / 1.0**: `dome_e8e8481_seq_t5large_10x100_blocks_B_mom7000_scale1.0`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2–6 | 0.330 / 0.563 | 0.696 | 78% | – | 235 | 328 | 46% | 100% |
| 2 | 7–11 | 0.404 / 0.601 | 0.687 | 91% | 77% | 269 | 633 | 54% | 100% |
| 3 | 12–16 | 0.462 / 0.640 | 0.685 | 94% | 84% | 403 | 1,297 | 60% | 100% |
| 4 | 2–6 | 0.444 / 0.622 | 0.684 | 79% | 86% | 232 | 325 | 47% | 100% |
| 5 | 7–11 | 0.453 / 0.634 | 0.683 | 92% | 84% | 257 | 592 | 53% | 100% |
| 6 | 12–16 | 0.435 / 0.619 | 0.681 | 94% | 84% | 371 | 1,205 | 59% | 100% |
| 7 | 2–6 | 0.441 / 0.645 | 0.677 | 84% | 85% | 211 | 301 | 48% | 100% |
| 8 | 7–11 | 0.436 / 0.650 | 0.681 | 91% | 85% | 257 | 580 | 52% | 100% |
| 9 | 12–16 | 0.427 / 0.637 | 0.680 | 96% | 85% | 386 | 1,271 | 62% | 100% |
| 10 | 2–6 | 0.417 / 0.635 | 0.671 | 79% | 85% | 213 | 292 | 47% | 100% |

**Fixed 14–18, 7,000 / 1.75**: `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.75`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 14–18 | 0.621 / 0.777 | 0.689 | 100% | – | 817 | 1,956 | 104% | 97% |
| 2 | 14–18 | 0.611 / 0.734 | 0.684 | 100% | 98% | 855 | 2,026 | 99% | 98% |
| 3 | 14–18 | 0.617 / 0.749 | 0.682 | 100% | 96% | 868 | 2,058 | 95% | 98% |
| 4 | 14–18 | 0.600 / 0.728 | 0.674 | 99% | 95% | 955 | 2,165 | 96% | 98% |
| 5 | 14–18 | 0.573 / 0.711 | 0.656 | 99% | 92% | 960 | 2,126 | 95% | 99% |
| 6 | 14–18 | 0.535 / 0.689 | 0.650 | 99% | 90% | 959 | 2,155 | 91% | 98% |
| 7 | 14–18 | 0.502 / 0.664 | 0.632 | 99% | 87% | 971 | 2,257 | 90% | 98% |
| 8 | 14–18 | 0.493 / 0.651 | 0.639 | 98% | 84% | 1,010 | 2,321 | 88% | 98% |
| 9 | 14–18 | 0.459 / 0.633 | 0.640 | 98% | 81% | 1,050 | 2,422 | 88% | 97% |
| 10 | 14–18 | 0.420 / 0.603 | 0.618 | 97% | 76% | 1,132 | 2,471 | 87% | 97% |

**Fixed 14–18, 7,000 / 1.0**: `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.0`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 14–18 | 0.515 / 0.670 | 0.698 | 96% | – | 456 | 1,956 | 64% | 97% |
| 2 | 14–18 | 0.512 / 0.660 | 0.693 | 96% | 94% | 456 | 1,962 | 64% | 98% |
| 3 | 14–18 | 0.505 / 0.677 | 0.696 | 96% | 94% | 456 | 1,955 | 62% | 98% |
| 4 | 14–18 | 0.484 / 0.679 | 0.686 | 97% | 93% | 468 | 1,993 | 64% | 98% |
| 5 | 14–18 | 0.500 / 0.689 | 0.682 | 97% | 92% | 470 | 1,908 | 65% | 99% |
| 6 | 14–18 | 0.475 / 0.663 | 0.674 | 96% | 91% | 449 | 1,868 | 62% | 99% |
| 7 | 14–18 | 0.478 / 0.670 | 0.672 | 97% | 90% | 456 | 1,914 | 64% | 99% |
| 8 | 14–18 | 0.465 / 0.663 | 0.671 | 96% | 89% | 463 | 1,894 | 62% | 99% |
| 9 | 14–18 | 0.452 / 0.653 | 0.663 | 96% | 88% | 461 | 1,943 | 63% | 99% |
| 10 | 14–18 | 0.448 / 0.648 | 0.650 | 97% | 86% | 470 | 1,896 | 64% | 99% |

**Fixed 14–18, 300 / 1.75**: `dome_e8e8481_seq_t5large_10x100_L14-18_mom300_scale1.75`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 14–18 | 0.660 / 0.786 | 0.651 | 99% | – | 1,937 | 1,956 | 134% | 97% |
| 2 | 14–18 | 0.365 / 0.507 | 0.516 | 96% | 61% | 3,783 | 2,455 | 124% | 96% |
| 3 | 14–18 | 0.007 / 0.010 | 0.002 | 41% | 2% | 8,407 | 3,566 | 111% | 78% |
| 4 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 44,747 | 4,789 | 106% | 12% |
| 5 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 83,405 | 4,481 | 104% | 1% |
| 6 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 128,022 | 4,156 | 95% | 0% |
| 7 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 183,053 | 3,698 | 94% | 0% |
| 8 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 252,356 | 3,139 | 90% | 0% |
| 9 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 360,807 | 2,583 | 207% | 0% |
| 10 | 14–18 | 0.000 / 0.000 | 0.000 | 0% | 0% | 490,672 | 2,017 | 513% | 0% |

**Fixed 14–18, 400,000 / 1.0 (paper's Eq. 8)**: `dome_e8e8481_seq_t5large_10x100_L14-18_mom400000_scale1.0`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 14–18 | 0.000 / 0.019 | 0.695 | 2% | – | 34 | 1,956 | 6% | 97% |
| 2 | 14–18 | 0.000 / 0.010 | 0.695 | 1% | 2% | 35 | 1,964 | 6% | 98% |
| 3 | 14–18 | 0.000 / 0.010 | 0.696 | 2% | 1% | 34 | 1,979 | 6% | 98% |
| 4 | 14–18 | 0.000 / 0.010 | 0.696 | 2% | 1% | 36 | 2,018 | 6% | 98% |
| 5 | 14–18 | 0.000 / 0.018 | 0.695 | 2% | 2% | 34 | 1,918 | 6% | 99% |
| 6 | 14–18 | 0.000 / 0.016 | 0.695 | 2% | 2% | 32 | 1,854 | 6% | 99% |
| 7 | 14–18 | 0.000 / 0.015 | 0.695 | 1% | 2% | 41 | 1,961 | 6% | 98% |
| 8 | 14–18 | 0.000 / 0.015 | 0.695 | 2% | 2% | 34 | 1,920 | 6% | 98% |
| 9 | 14–18 | 0.000 / 0.014 | 0.695 | 1% | 2% | 35 | 1,970 | 6% | 98% |
| 10 | 14–18 | 0.000 / 0.013 | 0.695 | 1% | 2% | 34 | 1,943 | 6% | 99% |

**Fixed 0–18, 5,000 / 1.75**: `dome_e8e8481_seq_t5large_10x100_cfg_L0-18_mom5000`.

| Round | Layers | New R@1 / R@10 | Old R@1 (sample) | New edits correct | Earlier edits correct | Largest update | \|δ\| | Arrives | On target |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0–18 | 0.728 / 0.845 | 0.682 | 99% | – | 890 | 1,956 | 99% | 97% |
| 2 | 0–18 | 0.665 / 0.813 | 0.650 | 100% | 95% | 980 | 2,099 | 101% | 97% |
| 3 | 0–18 | 0.690 / 0.825 | 0.607 | 100% | 94% | 1,027 | 2,344 | 100% | 97% |
| 4 | 0–18 | 0.610 / 0.760 | 0.528 | 100% | 90% | 1,056 | 2,580 | 98% | 95% |
| 5 | 0–18 | 0.557 / 0.707 | 0.413 | 99% | 84% | 1,756 | 2,945 | 96% | 92% |
| 6 | 0–18 | 0.426 / 0.576 | 0.229 | 95% | 68% | 6,041 | 3,487 | 92% | 79% |

Singular solve in round 7; final scores are of round 6.
