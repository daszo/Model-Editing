# Upstream DOME on t5-base: experiments and results (2026-11-30 to 2026-12-01)

Summary for building a presentation. Every number below was produced by a run on the home
server (one RTX 3090); the run folder is given for each table. Nothing here is copied from the
paper except where marked "paper".

## 1. Question

DOME (Zhang et al., WWW'26, arXiv 2603.02773) adds new documents to a trained generative
retrieval (GR) model by editing decoder FFN weights instead of retraining. The paper reports,
on NQ with t5-large, new-doc R@1 0.686 with almost no forgetting (old-doc R@1 0.696 -> 0.692).

We asked:
1. Does the authors' own (newly released) code reproduce this on t5-base?
2. How does it scale with the number of new documents (100 / 1,000 / 10,000)?
3. Does it survive repeated updates (new documents arriving in rounds)? This is the setting
   the MOSE work targets.

## 2. Setup

| Item | Value |
|---|---|
| DOME code | upstream `zhangzhen-research/DOME`, commit `5f6d2bc` (a full rewrite force-pushed upstream), used unmodified from `~/projects/GR/DOME` |
| Model | our t5-base GR model, 35 epochs (`data/output/t5-base-rq-ckpts/34.pt`), converted losslessly to HF format (`hf_34/`) |
| Data | NQ320k (`dqmis/NQ320K-NCI`): 109,650 docs; first 99,650 = old docs, last 10,000 = new docs (upstream's `split_data.py` rule; paper: 90/10 split) |
| docIDs | 4 tokens: 3-level residual quantization (128 codes, fit on old docs only) + 1 collision digit; new docs encoded with the frozen codebooks |
| Edit inputs per new doc | doc text + 10 generated pseudo-queries (docTTTTTquery), as in the paper |
| Test: old docs (dev1) | 6,036 real NQ dev queries for old docs |
| Test: new docs (dev2) | 1,794 real NQ dev queries for 1,770 of the new docs; never used in any edit |
| Decoding | constrained beam search over all 109,650 docIDs, 100 beams (upstream setting) |
| DOME hyper-parameters | upstream defaults (`mom2_update_weight` = 300, hybrid label 0.3 -> 1.0 over 50 steps, 400 steps max) |
| Edited layers | located with upstream's own `locate_layers.py`: decoder layers 0-4 on t5-base (paper: 14-18 on t5-large). Layers 6-10 (paper's position scaled to 12 layers) run as a comparison |

Data fixes made before the final runs (both verified against the raw dataset):
- Our data prep had dropped the 1,794 dev queries of the new docs; restored as `dev2.json`.
  A first 100-doc run that used train queries as a stand-in is kept but superseded
  (`runs/dome_upstream_t5base_100docs_train2test/`).
- Everything else (docs, train queries, dev1, pseudo-queries, docIDs) matches the source exactly.

Worth stating on a slide: the NCI version of NQ320k orders documents by popularity, so the
"last 10,000" new documents are the rarest ones (0.87 train queries per doc vs 8.6 for the
first 10,000). Upstream's split rule does the same.

## 3. Experiment 1: one-shot DOME, 100 / 1,000 / 10,000 new docs

All new docs of a run are added in a single DOME update. Runs:
`runs/dome_upstream_t5base_{100,1000,10000}docs/`. Unedited model: old-doc R@1 0.607,
R@10 0.829; new-doc R@1 0.000, R@10 0.002.

| New docs | Layers | Edit requests | Requests correct after update | Old docs R@1 | Old docs R@10 | New docs R@1 | New docs R@10 | New docs MRR | Test queries (new) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (unedited) | – | – | – | 0.607 | 0.829 | 0.000 | 0.002 | 0.001 | 1,794 |
| 100 | 0-4 | 3,829 | 99.95% | 0.573 | 0.808 | **0.653** | **0.832** | 0.712 | 101 |
| 100 | 6-10 | 3,829 | 100% | 0.546 | 0.780 | 0.564 | 0.733 | 0.621 | 101 |
| 1,000 | 0-4 | 38,478 | 71.3% | 0.574 | 0.800 | 0.275 | 0.518 | 0.359 | 1,012 |
| 1,000 | 6-10 | 38,478 | 80.6% | 0.457 | 0.708 | 0.374 | 0.556 | 0.436 | 1,012 |
| 10,000 | 0-4 | 383,708 | 3.1% | 0.602 | 0.822 | **0.000** | 0.003 | 0.003 | 1,794 |
| 10,000 | 6-10 | 383,708 | 10.3% | 0.303 | 0.550 | 0.003 | 0.033 | 0.012 | 1,794 |

Reference (paper / upstream README, t5-large):

| Source | Setting | Old docs R@1 / R@10 | New docs R@1 / R@10 |
|---|---|---|---|
| Upstream README | 100 docs | 0.698 -> 0.681 / 0.872 -> 0.863 | 0.723 / 0.762 |
| Paper Tables 2-3 | "new document set" (size not stated) | 0.696 -> 0.692 / 0.886 -> 0.883 | 0.686 / 0.880 |
| Paper Fig. 6 | 100 to 1,000 docs | "almost no degradation" | "slight decline" |

"Requests correct after update" = upstream's own check: the share of edit requests (doc text and
pseudo-query inputs, per docID token) the edited model gets right. It separates the two DOME
stages: the edit vectors (stage 2) reached their target for 100% of requests in every run, so
every failure is in the single closed-form weight update (stage 3).

Findings:
- **100 docs reproduces.** New docs go from unfindable to R@1 0.653 / R@10 0.832, in line with
  the README's t5-large result (0.723 / 0.762). Forgetting on t5-base is about twice the
  README's (old R@1 -0.034 vs -0.017).
- **It degrades fast with scale and collapses at 10,000.** New-doc R@1: 0.653 (100) -> 0.275
  (1,000) -> 0.000 (10,000). At 10,000 docs the update is so weak it changes almost nothing
  (old docs 0.607 -> 0.602), and only 3% of edit requests are satisfied.
- **Why:** each edited layer gets one linear update that must map every request's activation
  (3,072 dimensions on t5-base) to its own target. 3,829 requests (100 docs) fit; 383,708
  (10,000 docs) is 125x more targets than dimensions, many with near-identical activations
  but different target tokens. The least-squares solution averages them out: layer-0 update
  size falls from 242 (1,000 docs) to 76 (10,000 docs). t5-large (4,096 dimensions) would face
  the same problem.
- **The paper does not say how many docs Table 2 edits at once.** It defines the new set as
  10% of the corpus (about 10,000 docs for NQ), but only gives counts for Fig. 6 (100-1,000),
  and the README result is 100 docs. If Table 2 means all 10% in one update, it does not
  reproduce here. Open question for the authors.
- **Layer choice:** upstream's layer search picks 0-4 for t5-base; 6-10 is worse on old docs
  at every size, 3x slower (edit vectors need 280-380 optimisation steps per batch vs 40-60,
  because only one layer follows layer 10 to amplify the edit), and numerically unstable
  (layer-10 update norm 11,874 vs a weight norm of about 400).

### Slide: why one update cannot add 10,000 docs

What an edit request is (paper §5.2: ⟨query, docID prefix, target docID token⟩): "for this
input, after these docID tokens, the next token should be this one". DOME only creates a request
where the model currently predicts the token wrong, and computes one edit vector δᵢ per request.

  edit requests = new docs × 11 inputs × wrong docID tokens per input

- 11 inputs per doc: the doc text plus 10 pseudo-queries
- 4 docID tokens per input, of which about 3.5 are wrong on average (the first token is
  sometimes already right because nearby docs share their first code)

| New docs | Inputs (x 11) | Wrong tokens per input | Edit requests (= edit vectors δᵢ) |
|---|---|---|---|
| 100 | 1,100 | 3.48 | 3,829 |
| 1,000 | 11,000 | 3.50 | 38,478 |
| 10,000 | 110,000 | 3.49 | 383,708 |

So about 38 requests per new doc. Example for one doc with docID `$35$ $83$ $59$ $114$` and input
"who won the europa league": up to 4 requests, with prefixes (none), `$35$`, `$35$ $83$`,
`$35$ $83$ $59$` and targets `$35$`, `$83$`, `$59$`, `$114$`.

Paper notation (Eq. 7-8). DOME adds one update matrix Δ to each edited layer's W_out, solved
for all u edit requests at once:

  Δ = (V₁ − W_out K₁) K₁ᵀ (K₁K₁ᵀ + K₀K₀ᵀ)⁻¹

- Each request i wants its output moved by δᵢ, given its key kᵢ.
- Δ is the least-squares compromise over all u requests.
- ‖Δ‖_F (square every entry, add, take the root) is how much the layer changes in total.

Toy version, one number per vector, every kᵢ = 1, K₀K₀ᵀ = 2:
  Δ = Σδᵢkᵢ / (Σkᵢ² + K₀K₀ᵀ)

| Requests | What they want | Δ | Each request gets |
|---|---|---|---|
| 4 | δ = +1, +1, −1, +1 | 2 / 6 = 0.33 | 0.33 of ±1 |
| 100 | 52 want +1, 48 want −1 | 4 / 102 = 0.04 | 0.04 of ±1: fails |
| 100 | all want +1 | 100 / 102 = 0.98 | almost all of +1 |

Message: requests with similar keys but different docID targets cancel out. The denominator
grows with every request, the numerator only where requests agree. So the more conflicting
requests, the smaller the update, until it does nothing.

Measured (layer 0, t5-base, 3,072 key dimensions):

| New docs | Requests u | ‖Δ‖_F | Requests correct after update | New docs R@1 |
|---|---|---|---|---|
| 100 | 3,829 | 277 | 99.95% | 0.653 |
| 1,000 | 38,478 | 242 | 71% | 0.275 |
| 10,000 | 383,708 | 76 | 3% | 0.000 |

Take-away: one DOME update has room for a few thousand requests per layer. 10,000 docs need
about 384,000, so the update averages them away.

Why we doubt it works on t5-large either (expectation, not tested):

| | t5-base (ours) | t5-large (paper) |
|---|---|---|
| Key dimensions per layer (d₀) | 3,072 | 4,096 (1.33x) |
| All 5 edited layers together | 15,360 | 20,480 |
| Edit requests for 10,000 docs | 383,708 | about the same (requests depend on docs and docIDs, not on model size) |
| Requests per available dimension | 25x | about 19x |

t5-large gives only a third more room. With 10,000 new docs it would still face roughly 19x more
requests than dimensions, so the same averaging-away should happen. This is why we doubt the
paper's main result comes from one update with all 10% of the corpus, and why the batch size
behind Table 2 is a question for the authors.

## 4. Experiment 2: sequential DOME, 10 rounds x 100 docs

Each round adds 100 new docs to the model produced by the previous round, using upstream's
functions unchanged (`dome_sequential.py`). Layers 0-4. The preserved-knowledge statistic
(covariance of old-doc activations) is computed once on the original model and reused, which
is what chaining upstream's script does. Run: `runs/dome_seq_t5base_10x100/`.
Per-round scores: 1,000-query sample of dev1, 10 beams; final scores: full test sets, 100 beams.

| After round | Old docs R@1 | Old docs R@10 | Old docs: same top-1 as unedited model | All new docs so far R@10 | Newest batch R@10 | Earlier rounds' edit requests still correct | Layer-4 update norm | Edit time (s) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.604 | 0.797 | 1.000 | – | – | – | – | – |
| 1 | 0.576 | 0.774 | 0.765 | 0.690 | 0.690 | – | 358 | 167 |
| 2 | 0.527 | 0.725 | 0.639 | 0.688 | 0.735 | 97.5% | 415 | 135 |
| 3 | 0.468 | 0.671 | 0.535 | 0.699 | 0.800 | 95.1% | 461 | 136 |
| 4 | 0.404 | 0.603 | 0.456 | 0.671 | 0.686 | 88.7% | 500 | 127 |
| 5 | 0.320 | 0.506 | 0.362 | 0.592 | 0.713 | 79.9% | 565 | 135 |
| 6 | 0.236 | 0.426 | 0.266 | 0.483 | 0.696 | 67.4% | 680 | 141 |
| 7 | 0.153 | 0.309 | 0.174 | 0.389 | 0.696 | 51.8% | 815 | 153 |
| 8 | 0.068 | 0.160 | 0.078 | 0.246 | 0.631 | 33.7% | 1,022 | 218 |
| 9 | 0.008 | 0.038 | 0.010 | 0.121 | 0.578 | 15.1% | 1,378 | 414 |
| 10 | 0.001 | 0.009 | 0.001 | 0.060 | 0.465 | 5.4% | 2,106 | 714 |

Final, full test sets, 100 beams: old docs R@1 0.000 / R@10 0.002 (n = 6,036);
all 1,000 edited docs R@1 0.025 / R@10 0.047 (n = 1,015).

Compare with one update of the same size (Experiment 1, 1,000 docs, different docs from the
same pool): old docs R@1 0.574, new docs R@1 0.275.

Findings:
- **Sequential DOME collapses.** Each round still learns its own batch (newest batch R@10
  about 0.7 for 7 rounds) but destroys what came before. After 10 rounds the model retrieves
  almost nothing except the last batch.
- **Earlier rounds are overwritten:** 97.5% of earlier edits survive one more round, 5.4%
  survive to round 10. DOME only protects the original corpus, never earlier edits.
- **The decline accelerates.** As the model drifts, each round needs a larger update
  (layer-4 update norm 358 -> 2,106) and longer optimisation (167 s -> 714 s), which causes
  more damage. Already in round 1 the change to layers 0 and 4 is larger than the weights
  themselves (relative change 1.18 and 1.47).
- **Ten small updates are far worse than one big one** (old docs 0.001 vs 0.574 R@1). Splitting
  into rounds only helps if each round also protects what came before.
- Consistent with our earlier stream on the pre-rewrite code (`runs/dome_mose_10rounds_lambda100/`:
  old-doc R@10 0.829 -> 0.037 after 10 x 1,000 docs).

## 5. Experiment 3 (running): sequential DOME with the protection refreshed every round

Same 10 x 100 docs and settings as Experiment 2, but before every round after the first the
preserved-knowledge covariance is recomputed on the current, already edited model
(`--refresh_cov`). Hypothesis: the protection in Experiment 2 went stale because the old docs'
activations changed after round 1. Note: earlier rounds' new docs are still not in the
protected set. Run: `runs/dome_seq_t5base_10x100_refreshcov/` (started 2026-12-01 09:37,
about 1 h 15 min). **Results: unrun at the time of writing**; read them with
`./exp show dome_seq_t5base_10x100_refreshcov -m R@10` or `python3 runs/watch.py`.

## 6. Conclusions

1. Upstream DOME reproduces on t5-base for small batches: 100 new docs reach R@1 0.653 with
   modest forgetting (old R@1 0.607 -> 0.573).
2. A single DOME update does not scale: new-doc R@1 0.653 -> 0.275 -> 0.000 for 100 / 1,000 /
   10,000 docs. The cause is the closed-form update having far more targets than dimensions,
   not the edit vectors (which always reach their target).
3. The paper's main table does not state its batch size; whether it edits all 10% of the
   corpus at once is unclear and does not reproduce in that reading.
4. Sequential DOME collapses: after 10 rounds of 100 docs, old docs R@1 0.001 and earlier
   rounds 5% retained. DOME has no mechanism for repeated updates: its protection is
   computed once and only covers the original corpus.
5. This is the gap the MOSE work targets: keeping both the original corpus and earlier edits
   protected across rounds.

## 7. Side results

- t5-large GR training on this 3090 (bf16, batch 128, 8x accumulation = upstream effective
  batch 1,024): measured 0.515 s per batch (400 batches), so 50 epochs is about 3.2 days.
  Training was started and then cancelled; not run.
- `locate_layers.py` on t5-base (500 queries, prob drop per decoder layer 0-11): 0.046, 0.033,
  0.048, 0.048, 0.032, 0.022, 0.013, 0.014, 0.019, 0.031, 0.043, 0.007 (clean prob 0.919).
  Weak and flat; second bump at layers 9-10.
- The hybrid label (paper Eq. 9-10) is computed over the full vocabulary. At the last docID
  position, 93% of the unedited model's probability is on tokens the docID trie forbids
  (spot check, 150 requests), so the "soft" part of the label is mostly impossible docIDs.
  A trie-restricted variant is an untested idea.

## 8. Provenance

| Experiment | Command | Code version | Log |
|---|---|---|---|
| One-shot 100 / 1,000 / 10,000 | `runs/dome_upstream_edit.sh <run> <N> <dev2|all> [before]` via `runs/dome_upstream_queue.sh` | DOME `5f6d2bc`, model_editing `857f434` (+ the shell scripts) | `runs/dome_upstream_t5base_*docs/logs/main.log`, results in `edit_L*/eval.json`, `eval_before.json` |
| Sequential 10 x 100 | `dome_sequential.py --run_dir runs/dome_seq_t5base_10x100 --rounds 10 --docs_per_round 100 --sample_from dev2 --save_final` | DOME `5f6d2bc`, `dome_sequential.py` (uncommitted) | `runs/dome_seq_t5base_10x100/logs/main.log`, `metrics.jsonl`, `items.jsonl`, `layers.jsonl` |
| Sequential + refresh | same + `--refresh_cov`, `--run_dir runs/dome_seq_t5base_10x100_refreshcov` | same | `runs/dome_seq_t5base_10x100_refreshcov/logs/main.log` |

Shared settings (layer windows, covariance cache, checkpoint converter):
`runs/dome_upstream_t5base_common/`.

## 9. Suggested slide outline

1. Problem: adding documents to a GR model without retraining (DOME's claim).
2. Setup: t5-base, NQ320k, upstream code, test sets (one slide, the table in section 2).
3. Reproduction at 100 docs: before/after bars, ours vs README.
4. Scaling: new-doc R@1 and old-doc R@1 vs number of docs (100 / 1,000 / 10,000), plus
   "requests correct after update" (99.95% -> 71% -> 3%).
5. Why it breaks: the "Slide: why one update cannot add 10,000 docs" block in section 3.
6. Sequential editing: line chart over rounds 0-10 of old-doc R@1, newest-batch R@10 and
   earlier-edit retention (section 4 table).
7. Why: stale protection, earlier edits unprotected, growing updates.
8. Refreshed protection (Experiment 3), once its results are in.
9. Conclusion and the case for MOSE.
