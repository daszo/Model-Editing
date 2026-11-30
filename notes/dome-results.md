# DOME results, all versions

Generated from the `results.json` files, so nothing here was typed by hand.
Every version uses T5-base (`data/output/t5-base-rq-ckpts/34.pt`) on NQ320k,
with the DOME update as fixed in `common.py` (see `notes/dome-baseline-fix.md`).

**How to read the names**

- **Old docs** (C_init): queries for documents the model was trained on.
- **New docs** (C_new): queries for documents added by editing.
- **Batch N**: the 1,000 new documents added in round N.
- **λ**: how strongly the update protects old knowledge (`mom2_update_weight`).
- **R@k**: fraction of queries whose correct document is in the top k.
- **Residual drop**: how far the update moved the outputs toward the DOME targets.
- **Weight change**: ‖new W − W‖ / ‖W‖ on the edited layers.

## 1. All versions at a glance

Beams and test sets differ between rows, so compare rows with care (see the notes column).

| Version | Status | λ | Rounds × docs | Requests per doc | Old docs R@10: before → after | New docs R@10: before → after | Notes |
|---|---|---|---|---|---|---|---|
| 10-round stream | Full run | 100 | 10 × 1,000 | 11 | 0.829 → 0.037 | 0.001 → 0.018 | 100 beams, all docs in the trie; test queries, n = 6,036 old / 8,652 new |
| λ sweep, selected λ | Full run, one round | 3,000 | 1 × 1,000 | 9 | 0.804 → 0.778 | 0.003 → 0.148 | 10 beams, old docs + batch 1 in the trie; test queries, n = 1,000 old / 881 new |
| Probe | Not a result: 30 docs | 100 | 1 × 30 | 11 | 0.800 → 0.770 | 0.040 → 0.440 | 100 beams; n = 200 old / 25 new |
| Smoke, streaming | Not a result: 12 docs | 100 | 2 × 6 | 4 | 0.900 → 0.900 | 0.000 → 0.400 | 100 beams; n = 50 old / 10 new |

The smoke test of the λ sweep has its own table in section 4.

There is no 10-round DOME run at a good λ yet.

## 2. 10-round stream at λ = 100

`runs/dome_mose_10rounds_lambda100/`. 11 requests per doc (doc text + 10 pseudo-queries), 44,000 edit targets per round.

### Final scores (test queries, 100 beams, all documents in the trie)

|  | R@1 | R@10 | R@100 | MRR@100 | Queries |
|---|---|---|---|---|---|
| Old docs, no edit | 0.607 | 0.829 | 0.896 | 0.688 | 6,036 |
| Old docs, after 10 rounds | 0.007 | 0.037 | 0.123 | 0.017 | 6,036 |
| New docs, no edit | 0.000 | 0.001 | 0.037 | 0.001 | 8,652 |
| New docs, after 10 rounds | 0.005 | 0.018 | 0.053 | 0.009 | 8,652 |

### Per round (test queries, 10 beams)

'Old docs' is the fixed 1,000-query sample. Before any edit it scores R@1 0.609, R@10 0.801. 'Newest batch' is the batch added in that round.

| Round | Old docs R@1 | Old docs R@10 | Newest batch R@1 | Newest batch R@10 | Batch 1 R@10 | Seconds per doc | Edit seconds |
|---|---|---|---|---|---|---|---|
| 1 | 0.296 | 0.523 | 0.005 | 0.073 | 0.073 | 3.56 | 3,557 |
| 2 | 0.158 | 0.377 | 0.034 | 0.138 | 0.034 | 5.48 | 5,484 |
| 3 | 0.076 | 0.235 | 0.041 | 0.104 | 0.025 | 5.85 | 5,853 |
| 4 | 0.028 | 0.125 | 0.031 | 0.077 | 0.008 | 5.89 | 5,887 |
| 5 | 0.021 | 0.091 | 0.036 | 0.079 | 0.015 | 5.95 | 5,954 |
| 6 | 0.018 | 0.079 | 0.036 | 0.065 | 0.005 | 6.10 | 6,100 |
| 7 | 0.011 | 0.054 | 0.027 | 0.064 | 0.003 | 6.03 | 6,029 |
| 8 | 0.009 | 0.047 | 0.028 | 0.045 | 0.003 | 6.24 | 6,239 |
| 9 | 0.008 | 0.039 | 0.024 | 0.057 | 0.006 | 6.14 | 6,137 |
| 10 | 0.008 | 0.042 | 0.031 | 0.066 | 0.001 | 6.28 | 6,283 |

### Every batch after every round (R@10, test queries, 10 beams)

Read along the diagonal for how well a batch was learned when added, and down a column for how it fades.

| After round | Old docs | Batch 1 | Batch 2 | Batch 3 | Batch 4 | Batch 5 | Batch 6 | Batch 7 | Batch 8 | Batch 9 | Batch 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.523 | 0.073 |  |  |  |  |  |  |  |  |  |
| 2 | 0.377 | 0.034 | 0.138 |  |  |  |  |  |  |  |  |
| 3 | 0.235 | 0.025 | 0.053 | 0.104 |  |  |  |  |  |  |  |
| 4 | 0.125 | 0.008 | 0.022 | 0.044 | 0.077 |  |  |  |  |  |  |
| 5 | 0.091 | 0.015 | 0.007 | 0.015 | 0.039 | 0.079 |  |  |  |  |  |
| 6 | 0.079 | 0.005 | 0.009 | 0.007 | 0.014 | 0.026 | 0.065 |  |  |  |  |
| 7 | 0.054 | 0.003 | 0.007 | 0.003 | 0.002 | 0.014 | 0.028 | 0.064 |  |  |  |
| 8 | 0.047 | 0.003 | 0.012 | 0.007 | 0.003 | 0.010 | 0.017 | 0.027 | 0.045 |  |  |
| 9 | 0.039 | 0.006 | 0.005 | 0.007 | 0.007 | 0.008 | 0.017 | 0.012 | 0.019 | 0.057 |  |
| 10 | 0.042 | 0.001 | 0.004 | 0.003 | 0.006 | 0.007 | 0.004 | 0.015 | 0.008 | 0.028 | 0.066 |

## 3. λ sweep, one round

`runs/lambda_sweep_round1/`. Round 1 only: 1,000 docs, 9 requests per doc (doc text + 8 pseudo-queries), 36,000 edit targets.

### Validation scores for every λ (10 beams)

λ was chosen from this table only. Selection score = (new docs held out R@10 + old docs held out R@10) / 2, fixed before any result.

- New docs held out: the 2 pseudo-queries per doc kept out of the edit, n = 1,658.
- Old docs held out: train1 queries in neither the C0 set nor dev, n = 1,000.
- Edit inputs: a sample of the edit queries themselves, n = 1,000 (diagnostic, not used for selection).

These are not test scores. The old-docs set is training queries, so it starts higher than the test set does.

| λ | New docs held out R@1 | New docs held out R@10 | Old docs held out R@1 | Old docs held out R@10 | Edit inputs R@10 | Selection score | Residual drop | Weight change |
|---|---|---|---|---|---|---|---|---|
| No edit | 0.000 | 0.002 | 0.835 | 0.967 | 0.003 | — | — | — |
| 100 | 0.022 | 0.151 | 0.366 | 0.683 | 0.175 | 0.417 | 47.0% | 5.31 |
| 300 | 0.032 | 0.206 | 0.567 | 0.835 | 0.280 | 0.520 | 45.0% | 3.90 |
| 1,000 | 0.035 | 0.270 | 0.695 | 0.912 | 0.352 | 0.591 | 41.2% | 2.72 |
| **3,000 (selected)** | 0.030 | 0.246 | 0.776 | 0.945 | 0.319 | 0.596 | 35.6% | 1.88 |
| 10,000 | 0.010 | 0.124 | 0.811 | 0.960 | 0.143 | 0.542 | 27.0% | 1.16 |
| 30,000 | 0.000 | 0.041 | 0.830 | 0.964 | 0.044 | 0.503 | 17.7% | 0.68 |
| 100,000 | 0.000 | 0.011 | 0.831 | 0.967 | 0.013 | 0.489 | 8.8% | 0.31 |
| 300,000 | 0.000 | 0.005 | 0.834 | 0.968 | 0.006 | 0.486 | 3.8% | 0.13 |
| 1,000,000 | 0.000 | 0.003 | 0.834 | 0.967 | 0.004 | 0.485 | 1.3% | 0.04 |

### Selected λ on the test queries (10 beams, scored once)

n = 1,000 old-doc queries, 881 new-doc queries.

|  | Old docs R@1 | Old docs R@10 | Old docs MRR@10 | New docs R@1 | New docs R@10 | New docs MRR@10 |
|---|---|---|---|---|---|---|
| No edit | 0.608 | 0.804 | 0.678 | 0.000 | 0.003 | 0.001 |
| DOME, λ = 3,000 | 0.582 | 0.778 | 0.654 | 0.015 | 0.148 | 0.045 |

The no-edit old-docs R@10 here (0.804) differs slightly from the stream's 0.801 because this trie also contains batch 1's documents.

## 4. Smoke tests and probe (checks that the code runs, not results)

The sample sizes are tiny, so these numbers should not be cited. Only the 10-doc sweep's λ trend is informative: the good λ grows with the number of edits.

### Smoke test of the λ sweep

`runs/smoke_lambda_sweep_10docs/`. 10 docs, new docs held out n = 18, old docs held out n = 100, edit inputs n = 50.

| λ | New docs held out R@1 | New docs held out R@10 | Old docs held out R@1 | Old docs held out R@10 | Edit inputs R@10 | Selection score | Residual drop | Weight change |
|---|---|---|---|---|---|---|---|---|
| No edit | 0.000 | 0.000 | 0.830 | 0.990 | 0.000 | — | — | — |
| **100 (selected)** | 0.667 | 0.778 | 0.850 | 0.990 | 0.940 | 0.884 | 92.2% | 0.42 |
| 10,000 | 0.111 | 0.444 | 0.840 | 0.990 | 0.680 | 0.717 | 43.4% | 0.12 |
| 1,000,000 | 0.000 | 0.000 | 0.830 | 0.990 | 0.000 | 0.495 | 1.2% | 0.00 |

### Probe and streaming smoke test (100 beams)

The probe ran twice with the same scores after round 1: 11.49 s per doc before the z-vector speed-up (`logs/dome.log`) and 4.69 s per doc after it (`logs/dome2.log`). The table shows the second run.

| Run | Set |  | R@1 | R@10 | R@100 | MRR@100 | Queries |
|---|---|---|---|---|---|---|---|
| Probe (`runs/probe_z_vector_speed/`, 30 docs) | Old docs | no edit | 0.600 | 0.800 | 0.875 | 0.674 | 200 |
|  | Old docs | after edit | 0.605 | 0.770 | 0.865 | 0.666 | 200 |
|  | New docs | no edit | 0.000 | 0.040 | 0.120 | 0.006 | 25 |
|  | New docs | after edit | 0.240 | 0.440 | 0.640 | 0.322 | 25 |
| Streaming smoke (`runs/smoke_streaming_pipeline/`, 2 × 6 docs) | Old docs | no edit | 0.640 | 0.900 | 0.960 | 0.744 | 50 |
|  | Old docs | after edit | 0.660 | 0.900 | 0.940 | 0.762 | 50 |
|  | New docs | no edit | 0.000 | 0.000 | 0.100 | 0.001 | 10 |
|  | New docs | after edit | 0.100 | 0.400 | 0.700 | 0.210 | 10 |

## 5. Caveats

- **λ = 100 was uncalibrated.** It is the repo default. The 10-round numbers show what that default does, not what DOME can do.
- **The selected λ has been scored on one round only.** Forgetting compounds over rounds, so round-1 scores don't predict round 10.
- **The sweep edits 9 requests per doc, the stream 11.** The best λ grows with the number of edits, so a stream with 11 requests per doc may want a slightly higher λ than 3,000.
- **The DOME update is our fix of the released code,** which could not run as published. `notes/dome-baseline-fix.md` lists every change.
- **These scores are not comparable to the DOME paper's tables.** This is t5-base; the paper's numbers come from t5-large.

## 6. Provenance

All runs were executed on this server (RTX 3090) at git HEAD `7449422` plus uncommitted changes. Commands and output paths below are as recorded at run time, so they show the former folder names; `runs/README.md` translates them.

| Version | Command | Started | Diff md5 | Log | Code snapshot |
|---|---|---|---|---|---|
| 10-round stream | `run_stream.py edit --run_dir runs/stream_20261028 --method dome` | 2026-10-28 18:35:08 | `f64d719c` | `runs/dome_mose_10rounds_lambda100/logs/dome.log` | `runs/dome_mose_10rounds_lambda100/code/` |
| λ sweep | `lambda_sweep.py --out_dir runs/lambda_sweep_20261029 --dome_lams 100,300,1000,3000,10000,30000,100000,300000,1000000 --mose_lams 0,10,100,300,1000,3000,10000,30000,100000` | 2026-10-29 12:43:05 | `f64d719c` | `runs/lambda_sweep_round1/sweep.log` | `runs/lambda_sweep_round1/code/` |
| Smoke, λ sweep | `lambda_sweep.py --out_dir runs/lambda_smoke --max_docs 10 --n_retain 100 --n_efficacy 50 --dome_lams 100,10000,1000000 --mose_lams 0,100,10000` | 2026-10-29 12:40:18 | `f64d719c` | `runs/smoke_lambda_sweep_10docs/sweep.log` | none |
| Probe | `run_stream.py edit --run_dir runs/probe_20261028_1641 --method dome` | 2026-10-28 16:49:14 | `f64d719c` | `runs/probe_z_vector_speed/logs/dome2.log` | none |
| Smoke, streaming | `run_stream.py edit --run_dir runs/smoke_20261028_1624 --method dome` | 2026-10-28 16:39:30 | `645c0e1c` | `runs/smoke_streaming_pipeline/logs/dome.log` | none |

No-edit baselines come from each run's `base.json` (log: `logs/prep.log`), or from the `base` and `base_test` fields of the sweep's `results.json`.
