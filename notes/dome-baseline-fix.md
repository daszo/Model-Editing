# Changes for the DOME baseline fix and the streaming experiment (2026-10-28)

This note records every code change made to get a working DOME baseline and to
run the 10-round streaming comparison of DOME vs MOSE, with the motivation and
the evidence for each. It is written so each change can be justified later
(reviewers, supervisor, paper appendix).

**Ground rules followed**

- `DOME.py` (thin wrapper, hook-protected) and `MOSE.py` (the method under
  study) were **not modified**. All fixes live in `common.py`, the shared
  pipeline both wrappers import.
- The user explicitly asked for the DOME errors to be fixed (2026-10-28). The
  repo's policy for fixes to the baseline is that they land as their own commit.
- Every change is either (a) a **bug fix** that makes code do what the paper
  (or the code's own comments/log lines) says it does, (b) a
  **compatibility fix** for the installed library versions, or (c) a
  **speed/memory change** that provably leaves results unchanged. Anything that
  changes the experiment itself is listed separately under "Experiment-design
  choices" and flagged as such.

Reference for "upstream": the original repository at `../DOME_2`
(github.com/zhangzhen-research/DOME, HEAD `c57ea5f`). Its editing code is
byte-identical to this repo's baseline commit `778cb53`, apart from the
2026-08-31 path / `--gr_checkpoint` fixes.

---

## 1. Why the DOME baseline needed fixing at all

As released, DOME's stage 3 (the weight update) cannot run. There are several
independent faults, each hidden behind the previous one, so fixing one only
exposes the next. Without fixes there is **no DOME number to compare MOSE
against**.

| # | Upstream fault (DOME_2/DOME.py) | Symptom |
|---|---|---|
| 1 | `main()` calls `editor.apply_docid_edit(...)` (`:2770`), a method that does not exist | `AttributeError` before any edit |
| 2 | No code turns `{query, target_docids}` requests into per-position targets, but the editor reads `target["position"]` (`:841`) | `KeyError: 'position'`, **for MOSE too** |
| 3 | Update reads `self.hparams.covariance_data_file` (`:1832`) and `self.hparams.mom2_eps` (`:1839`); neither field exists | `AttributeError` |
| 4 | Update math is shape-invalid: d_model keys and a d_model covariance multiplied against `wi` [d_ff, d_model] and `wo` [d_model, d_ff] (`:1817-1867`) | `RuntimeError` (shape mismatch) on every T5, since d_model ≠ d_ff |
| 5 | Covariance collector sizes the statistic to d_model (`:1653`), records the FFN block's **output** instead of the keys, reads the undeclared `hparams.stats_batch_size` (`:1657`), and tests `precision == "fp32"` while the default is `"float32"` (`:1641`), so it silently accumulates in fp16 | wrong statistic + `AttributeError` |
| 6 | z-vector optimizer reuses a decoder prefix cache across optimization steps (`:1020-1022`); with transformers ≥ 5 that cache is mutated in place by `forward()` | `RuntimeError: backward through the graph a second time` at the first docID position > 0, **for MOSE too** |

Fault 4 was confirmed by replaying the four upstream update lines with t5-base
shapes on random tensors: both `delta_wi` and `delta_wo` raise shape errors.
Fault 6 was found by the smoke test (section 5).

Fault 1 was already fixed by the earlier refactor into `common.py`, where
`run()` calls the real `apply_dome_edit`. Faults 2–6 are fixed below.

---

## 2. Changes to `common.py`

### 2.1 Missing hyperparameter fields (fault 3, fault 5)

**Change.** Added to `T5DocIDEditHyperParams`:
- `covariance_data_file: Optional[str] = None`, which `initialize_hyperparameters`
  now sets from `--cov_data_file`
- `stats_batch_size: int = 64`
- `mom2_eps: float = 1e-4` (see 2.3)

**Motivation.** The code already read these names; they were simply never
declared. Declaring them is the minimal fix and does not change what the code
was written to do.

### 2.2 DOME's weight update rewritten to the paper's Eq. 8 (fault 4)

**Change.** `_compute_weight_update` now computes, for the FFN output
projection `wo` only:

    Delta = (V1 - W K1) K1^T (K1 K1^T + lam (C0 + eps I))^-1

- W = `wo` weight [d_model, d_ff]
- K1 = edit keys = inputs to `wo` (post-ReLU, d_ff)
- V1 = z-vectors = desired outputs of `wo` (m + delta)
- C0 = E[k k^T] over the preserved corpus (d_ff × d_ff)
- lam = `mom2_update_weight` (100, the repo default)

It is solved with `torch.linalg.solve`, not an explicit inverse.

**Motivation.** The paper (notes/paper.md, Eq. 4–8 and §5.3) defines DOME's
update exactly like this:
- Keys are k = σ(W_in x), so they are d_ff-dimensional.
- The edited matrix is W_out only.
- The preservation term is K0 K0^T.

The released code instead updated `wi` and `wo` from d_model keys. That is
shape-invalid and contradicts the paper. The only consistent implementation is
the paper's own equation, so the fix restores the method **as published** and
does not invent a new one. The `wi` update was removed because the paper never
edits W_in and it cannot be made dimensionally valid.

Using the mean second moment C0 scaled by lam (instead of the raw sum K0 K0^T)
is the MEMIT convention. MOSE's official code uses the same convention for its
own λ, so both methods share one λ and one C0 and differ only in the update.

### 2.3 Ridge term on C0 (fault 3, `mom2_eps`)

**Change.** C0 + eps·I, with eps = `mom2_eps` (1e-4) × the mean diagonal of
C0, i.e. relative to C0's scale.

**Motivation.**
- Upstream's update already added `mom2_eps * I` to C, but never declared the
  field.
- T5's FFN uses ReLU, so some key dimensions are **exactly zero in every
  sample** (dead units). That makes C0 and K1 K1^T singular, and `solve`
  fails. The smoke test hit this: `linalg.solve: input matrix is singular` at
  layer 7.
- The log now counts never-active dimensions per layer: 0 / 16 / 36 / 94 at
  layers 6 / 7 / 8 / 9 on the 1,000-query smoke statistic.
- Where keys are zero the update is zero for any eps, so the ridge only makes
  the problem well-posed. Its size (≈1e-4 of C0's scale, times lam) is
  negligible next to K1 K1^T on active dimensions.

### 2.4 DOME's keys and C0 now taken at the input of `wo` (faults 4, 5)

**Change.**
- `_extract_key_vectors_batch` now traces `decoder_module_tmp` (`...DenseReluDense.wo`) with `retain_input=True`.
- `_collect_docid_activations_batch` now records that module's **input**, not its output.
- `docid_layer_stats_optimized` now sizes the statistic to `d_ff`.
- The dtype test now accepts `"float32"` and only uses fp16 when fp16 is asked for.

**Motivation.** Eq. 8 needs K1 and K0 to be the keys of the edited linear map
W_out, i.e. its inputs, in d_ff. Upstream traced the whole `DenseReluDense`
block. Its input is the d_model hidden state, and its output is the value, not
the key; neither is the key of any single linear map. The upstream log line
itself says the covariance "should be [3072, 3072] for T5 FFN internal
activations", which is exactly what is computed now. The dtype test was a
plain string-mismatch bug.

### 2.5 Per-position target expansion (fault 2), new `expand_requests_to_targets`

**Change.** A new function turns each request `{query, target_docids}` into
one target per docID position:

    {query, position: p, target_docid: target_docids[p], full_target_docids, case_id}

`run()` calls it before `apply_edit`, for DOME and MOSE alike.

**Motivation.**
- The editor (grouping, z-vectors, keys) reads `position`, `target_docid` and
  `full_target_docids`, but no code produced them. Upstream presumably did this
  inside the missing `apply_docid_edit`.
- Position p edits token p with the previous tokens teacher-forced. This is
  what the editor's own decoder-context code (`_build_decoder_input_with_context`)
  assumes.
- The EOS after the last token is not edited: the docID trie makes it the only
  legal continuation once the 4 tokens are generated.

### 2.6 z-vector optimizer: chunking and length-sorting (speed/memory, results unchanged)

**Change.**
- `_compute_z_vectors_batch` is now a wrapper. It splits a position group into
  chunks of `z_batch_size` (new field, default 64; the experiment uses 256)
  and calls the original routine, renamed `_compute_z_vectors_chunk`, on each.
- Targets are chunked in order of input length, and results are put back in
  the caller's order.
- The training-loop timer line now also logs the steps used and the batch size.

**Motivation.**
- A realistic round has 1,000 docs × 11 requests = 11,000 targets per
  position, with documents up to 512 tokens. Upstream optimizes them as one
  batch, and the batched encoder pass alone does not fit in 24 GB.
- Chunking is exact: every row has its own delta, its own Adam state
  (elementwise) and its own loss term, so the result does not depend on which
  rows share a batch.
- Length-sorting is needed because a position group interleaves ~10-token
  pseudo-queries with 512-token documents. Mixed chunks pad every row to 512,
  so each of up to 300 steps pays full-document cross-attention.

**Evidence (probe, 30 docs / 1,320 targets, same data):**
- Before sorting: edit time 345 s (TPD 11.5 s/doc).
- After sorting: 141 s (TPD 4.7 s/doc).
- The edit residuals (302.90 vs 302.90 at layer 6, and so on) and every
  reported metric are identical up to float noise (`runs/probe_z_vector_speed/logs/dome.log` vs `dome2.log`).

### 2.7 transformers ≥ 5 compatibility in the z-vector optimizer (fault 6)

**Change.** Each optimization step now runs the decoder on the full decoder
input (`decoder_input_ids=dec`, `use_cache=False`). Previously it built a
prefix cache once and fed only the last token.

**Motivation.**
- In transformers 5 (installed: 5.16.1), cache objects are mutable, and
  `forward()` appends the step's keys and values to them. Those entries depend
  on the trainable delta, so the next step's `backward()` runs through an
  already-freed graph.
- Trimming the cache with `crop()` was tried and does not work: the cropped
  slice is still a view of the step's graph.
- The decoder input is only position + 1 ≤ 4 tokens, so recomputing it costs
  almost nothing. Because decoder self-attention is causal, the last position
  computes the same thing the cache was shortcutting.
- The edit hook still writes at index −1, which is the target position.
- This fix is required for MOSE as well, since both use this optimizer.

---

## 3. New files

- **`run_stream.py`**: the streaming experiment.
  - `prep` builds the shared data split, the preserved corpus, C0 and the no-edit baseline.
  - `edit --method dome|mose` runs all rounds for one method.
  - Every result file carries the git SHA, a fingerprint of any uncommitted
    diff, the exact command, the host and the GPU.
- **`stream_report.py`**: renders the result files as paper-style markdown
  tables (Table 2 and Table 3 of the DOME paper, plus a streaming summary and
  the per-round A[r][s] matrices). No number is typed by hand.
- **`.gitignore`**: added `runs/`, so logs, results and edited models
  (~0.9 GB each) stay out of git.

Both new files follow the repo's type-annotation rule (`.claude/scripts/check.sh` passes).

---

## 4. Experiment-design choices (these define the experiment; flagged)

| Choice | Value | Why |
|---|---|---|
| New-document stream | C_new (corpus2, 10,000 docs) shuffled with seed 0 into **10 disjoint rounds of 1,000** | User's spec: "the remainder of the data, 1/10 per step". |
| Edit inputs | document text + 10 pseudo-queries per doc | DOME paper protocol (Pseudo-queries via docTTTTTquery; repo default `pseudo_num=10`). |
| C_new test queries | real NQ queries for the new docs (`train2.json`, 8,730 over 8,361 docs) | Never edited in, and never seen by the base model. |
| Test isolation | any test query whose exact text (case-insensitive) also appears among the round's edit inputs is **dropped** and counted in `config.json` | Repo rule: test queries are never fed into an edit. Dropping from the test set, not from the edit inputs, keeps the method's inputs unchanged. |
| C_init test queries | `dev.json` (6,036, all initial-corpus docs); 1,000 sampled (seed 0) after every round, all 6,036 in the final evaluation | Per-round evaluation of all 6,036 would multiply eval time ~6×. |
| Trie | grows each round (initial corpus + rounds edited so far); equals the full corpus after the last round | A document can be retrieved only after it has been added. A trie fixed at the full corpus would let undeleted, unedited docs be predicted, and a trie fixed at the initial corpus makes new docs unreachable (fake forgetting). |
| Preserved corpus for C0 | 10,000 `train1` queries (seed 0, dev queries excluded), teacher-forced at all 4 positions → ~40k keys per layer | Paper: "K0 estimated from abundant inputs of the original corpus". 40k keys is ~13× the 3,072 dimensions. Collection runs at ~34 forward passes/s, so the full 298k would take ~10 h per layer. |
| C0 shared by both methods | computed **once** in `prep` (MOSE's collector) into a run-local cache; DOME's code loads the identical cache entry (same cache key) | Removes C0 as a source of difference between the methods. The cache is run-local, so no statistic from another checkpoint is reused. |
| C0 fixed over the stream | computed on the base model before any edit, never refreshed | This is the "stale K0" condition the streaming diagnostic studies (notes/diagnostic-plan.md). |
| Layers | decoder layers 6–9 (docID positions 0–3, DOME's position→layer map) | DOME's code. MOSE's official code uses fixed layer ranges too (its paper's layer selection is off in every released config and shape-invalid as written). |
| λ | `mom2_update_weight = 100` (repo default) for both; MOSE `preserve_lambda = 1.0` (official default) | Defaults, not tuned. Both methods use the same value. |
| DOME application order | DOME's own: all position groups' Δ accumulated, applied at the end of a round | Unchanged DOME behaviour. MOSE writes each rotation immediately, which is how its official code works. |
| Decoding | constrained beam search; 10 beams after every round (R@1, R@10, MRR@10), 100 beams in the final evaluation (R@1/10/100, MRR@100) | R@100 needs 100 beams. Using 100 beams in all ~130 per-round evaluations would cost ~5× more. BWT and the A matrix use the 10-beam numbers consistently. |
| Query length | evaluation inputs truncated to 32 tokens, as in GR training; edit inputs keep DOME's 512 | Matches how each part was trained or written. |
| TPD | editing wall time per round ÷ docs in the round, averaged over rounds; excludes evaluation and the one-time C0 | Matches the paper's definition (editing time per new document). The methods run one after the other on one GPU, so timings are not shared. |
| Hardware | RTX 3090 capped at 200 W | The card hard-hung at 350 W under sustained load (2026-09-14). |

---

## 5. Verification

| Step | Run dir / log | Result |
|---|---|---|
| Repo checks | `.claude/scripts/check.sh` | PASS: syntax, `DOME.py` unchanged, CRLF, annotations |
| Smoke: 2 rounds × 6 docs, 3 pseudo | `runs/smoke_streaming_pipeline/logs/{prep,dome,mose}.log` | Both methods run end to end. Before the fixes in 2.3 and 2.7 they failed with the errors listed in section 1 |
| Probe: 1 round × 30 docs, 10 pseudo, chunk 256 | `runs/probe_z_vector_speed/logs/{dome,dome2}.log` | Peak GPU 17.9 GB. Length-sorting gave the same results 2.4× faster (section 2.6) |

The smoke and probe numbers come from 10–25 test queries. They prove the
pipeline works; they say nothing about the methods. The real numbers come from
the full run.
