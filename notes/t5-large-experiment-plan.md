# t5-large: repeating the t5-base experiments

> **We use a newly pre-trained t5-large GR model** (downloaded as `release.zip`, received 2026-12-02,
> unzipped to `data/output/t5-large-release/` with its own data `data/nq320k_release/`). It is
> already fully trained, so no t5-large training of our own is needed for these experiments
> (details in section 0).

## Full-retraining baseline (started 2026-12-07)

t5-large trained from scratch on **all 109,739 release docs** (old + new), to compare the edits with.
`runs/t5large_full_retrain.sh` (after a crash or reboot, run it again: it resumes at the last finished epoch);
watch with `python3 runs/watch.py -w`. Model: `data/output/t5-large-full-retrain/final`; scores:
`runs/t5large_full_retrain/eval.json` (dev1, dev2, and the 100- and 1,000-doc edited subsets).

- Upstream recipe: 50 epochs, lr 1e-3, effective batch 1,024; 1,505,910 pairs.
- New docs get doc text + 10 pseudo-queries, as in the DOME edits, and no real queries. Old docs
  also have their real training queries.
- docIDs unchanged (codebook fit on old docs), so every model is scored against the same docIDs.
- Caveat: the release lacks its old-doc pseudo-queries, so ours were carried over
  (`build_release_qg.py` -> `data/nq320k_release_full/`). They may differ from those the release model saw.

**Result (finished 2026-12-11): training diverged.** The loss fell to 0.125 at epoch 35, then rose
(0.21, 0.78, 2.4, … 38.9 at epoch 42). `final` scores about 0 everywhere (`eval.json`). Probable cause:
bf16 mixed precision (upstream trains in fp32). This is not proven. Use the pre-divergence checkpoint **epoch29**.
Scores at 100 beams (`eval_epoch29.json`, `eval_epoch34.json`):

| Checkpoint | dev1 (old) R@1 / R@10 | dev2 (new) R@1 / R@10 | 100-doc subset | 1,000-doc subset |
|---|---|---|---|---|
| epoch29 | 0.685 / 0.872 | 0.558 / 0.733 | 0.545 / 0.743 | 0.554 / 0.736 |
| epoch34 | 0.684 / 0.864 | 0.552 / 0.736 | 0.505 / 0.752 | 0.555 / 0.736 |

- This baseline is **not** the paper's "From Scratch" (0.696 / 0.693 R@1). The paper's version most likely
  also trained on real queries for the new docs. Ours did not, which explains the lower dev2 score.
- GPU check 2026-12-11: a 60-minute memtest_vulkan run at the 200 W cap passed with 0 errors (max 67 °C).
  There were no Xid errors during the training run. The GPU is not the suspect for the divergence.

## Queue and progress (set up 2026-12-02)

All experiments below are in one queue, in the recommended order (layer search, 1, 4, 5, 2, 3):

```bash
cd ~/projects/GR/model_editing
nohup setsid runs/t5large_queue.sh > /dev/null 2>&1 < /dev/null &   # start the whole queue
python3 runs/watch_t5large.py -w                                     # live view, refreshes every 10 s
```

`runs/watch_t5large.py` shows per step whether it is done, running or queued, how long it took or
has run, what it is doing now (z batch x/y, round x/10, evaluation %), the results once a step is
finished, and the expected finish time of the whole queue. Until the first step finishes it uses
the guesses in section 2; after that it rescales them by the measured t5-large/t5-base speed.
The queue writes start/end times to `runs/t5large_queue.log` and stops at the first failing step.

Status: **queue started 2026-12-02 10:17 UTC.** Layer search done (2 min,
`runs/dome_upstream_t5large_common/layer_effects.json`): it picks **layers 6-10**, not the paper's
14-18, so the one-shot runs use both windows (L14-18 and L6-10); the sequential runs use L14-18 as
the plan says. Expected total with the guesses below: about 2.5 days (finish around Fri 4 Dec);
the watcher's estimate updates once experiment 1 has finished.

Change 2026-12-03 06:10 UTC: experiment 3 (10,000 docs) runs **only on the paper's layers 14-18**,
not also on 6-10, to halve its time (measured t5-large speed is ~5x t5-base, so two windows would
have taken ~4 days). Experiment 2 was already running and keeps both windows. Done by stopping the
`t5large_queue.sh` shell (experiment 2's process kept running) and starting
`runs/t5large_queue_part2.sh`, which waits for experiment 2 and then runs experiment 3 with
`WINDOWS=L14-18`. Expected end of the queue: about Sat 5 Dec afternoon.

Queue finished 2026-12-05 12:43 UTC, all steps rc=0 (results: `python3 runs/watch_t5large.py`).
Experiment 3 (10,000 docs, L14-18): old R@1 0.651 / R@10 0.863, new R@1 0.000 / R@10 0.021
(n=1,891), requests correct after the update 4.4%, edit vectors 98.3% on target, 48.5 h for the
edit vectors. Same collapse as t5-base (3%); Table 2 (0.686 / 0.880) not reproduced as one update.
Follow-up: `runs/mom2_sweep_t5large_1000docs.sh` (mom2_update_weight 30/100/1000/3000 on the
cached 1,000-doc edit vectors) to tell tuning from capacity.

Sweep done 2026-12-05 14:35 UTC (`runs/mom2_sweep_t5large_1000docs/`, DOME 5f6d2bc). New-doc R@1 /
old-doc R@1 / requests correct: w=30 0.370 / 0.635 / 78.8%, w=100 0.369 / 0.639 / 78.6%,
w=300 (exp 2) 0.360 / 0.647 / 78.0%, w=1000 0.348 / 0.659 / 76.0%, w=3000 0.305 / 0.669 / 71.1%.
The weight only trades old against new docs; new-doc R@1 tops out at ~0.37 (100 docs: 0.723).
Reading: capacity limit of one update, not a tuning issue. Most of it is experiment 3 (10,000 docs); experiments 1, 4 and 5 are done
in roughly the first 7-8 hours.

Status 2026-12-02. This lists every experiment run on t5-base (2026-11-30 to 2026-12-01), with the
exact command, so the same set can be run on t5-large (the downloaded model, section 0). Results for t5-base are in
`notes/experiments-summary-2026-12-01.md`; the t5-base numbers to compare against are repeated here.

## 0. The t5-large model: use the downloaded one

**Use the downloaded, already trained t5-large for every experiment below. Do not resume our own
t5-large training.**

| | |
|---|---|
| Model | `data/output/t5-large-release/` (HF format, 24 decoder layers, d_ff 4,096, 128 docID tokens). Unzipped from `release.zip` (2.8 GB, received 2026-12-02) |
| Data | `data/nq320k_release/`, from the same zip. **The model only works with this data folder**: pass it as the data dir everywhere (`DATA=` / `--data_dir`) |
| Check (run 2026-12-02) | 500 queries per set, 100 beams: old docs (dev1) R@1 **0.730**, R@10 0.872, R@100 0.914; new docs (dev2) R@1 0.000, R@10 0.006 (unedited, as expected). Paper: 0.696 / 0.886. Command and output: `runs/t5large_release_check/` (`eval_500.json`, `main.log`) |

How the release data differs from ours (`data/nq320k/`, used for all t5-base runs):

| | release (`nq320k_release`) | ours (`nq320k`) |
|---|---|---|
| Old docs (corpus1) | 99,739 | 99,650 |
| New docs (corpus2) | 10,000 (different docs) | 10,000 |
| Doc order and docIDs | own order, own RQ codebook (`rq_model.joblib` included) | NCI order, our RQ codebook |
| Doc text | cut to the first 200 words | full text |
| dev1 / dev2 test queries | 5,939 / 1,891 | 6,036 / 1,794 |
| train1 (real queries, used for C₀) | 298,781 | 298,643 |
| Pseudo-queries for new docs (`train2.json.qg.json`) | 100,000 | 100,000 |
| Not included | `train1.json.qg.json`, `train2.json` (only needed for training) | |

So t5-large results are **not on the same split** as the t5-base results: different new docs,
different docIDs, different test queries. Compare trends (how results change with 100 / 1,000 /
10,000 docs and over rounds), not individual numbers. A same-split comparison would need t5-base
retrained on the release data, or our own t5-large finished.

Our own t5-large training (`train_gr_accum.py`, our data, `data/output/t5-large-dome-gr/`) is
**paused after epoch 14 of 50** and is not needed for this plan. Its resume state is kept in
`resume/` (about 9 GB) in case the same-split comparison is wanted later; resume command:

```bash
cd ~/projects/GR/model_editing; T=$PWD/data/output/t5-large-dome-gr
nohup setsid .venv/bin/accelerate launch --mixed_precision bf16 --num_processes 1 --num_machines 1 \
    --dynamo_backend no train_gr_accum.py --data_dir ../DOME/data/nq320k \
    --model_path ../huggingface/t5-large --output_dir $T >> $T/train.log 2>&1 < /dev/null &
```

## 1. Setup per model (once)

Everything that depends on the model goes in its own folder. **Do not reuse the t5-base covariance
cache:** upstream names the cache files by layer only (`decoder.block.N...mom2_400000.pt`), so a
t5-base cache would silently be loaded for t5-large.

```bash
cd ~/projects/GR/model_editing
L=$PWD/data/output/t5-large-release
D=$PWD/data/nq320k_release
C=$PWD/runs/dome_upstream_t5large_common; mkdir -p $C/stats

# layer search (upstream stage a); t5-base gave 0-4, the paper gives 14-18 for t5-large
cd ../DOME && ../model_editing/.venv/bin/python scripts/locate_layers.py --data_dir $D --model_path $L \
    --output $C/layer_effects.json && cd -

echo '{"layers":[14,15,16,17,18]}' > $C/hp_L14-18.json          # the paper's / upstream default
# plus one file for the window locate_layers picks, if different, e.g.:
# echo '{"layers":[a,b,c,d,e]}' > $C/hp_La-e.json
```

On t5-base the layer search disagreed with the scaled paper position (0-4 vs 6-10), so on t5-large
check whether it picks 14-18. If it does, run one window; if not, run both, as on t5-base.

## 2. Experiments

t5-base duration is measured; t5-large duration is a guess (2-3x: 3x the parameters, 1.33x wider
FFN keys) until the first run measures it.

| # | Experiment | t5-base run (results) | t5-base took | t5-large guess |
|---|---|---|---|---|
| 1 | One-shot DOME, 100 new docs (+ unedited baseline) | `runs/dome_upstream_t5base_100docs` | 34 min (2 windows + baseline) | 1.5 h |
| 2 | One-shot DOME, 1,000 new docs | `runs/dome_upstream_t5base_1000docs` | 2 h 8 min | 5 h |
| 3 | One-shot DOME, 10,000 new docs | `runs/dome_upstream_t5base_10000docs` | 19 h 20 min | 2 days |
| 4 | Sequential DOME, 10 rounds x 100 docs, C₀ fixed | `runs/dome_seq_t5base_10x100` | 52 min | 2.5 h |
| 5 | Sequential DOME, 10 x 100, C₀ recomputed every round | `runs/dome_seq_t5base_10x100_refreshcov` | 71 min | 3.5 h |

Recommended order: 1, 4, 5, 2, then 3. Experiments 1, 4 and 5 answer the main questions in a
morning; 3 is long and on t5-base only confirmed that one update cannot hold 10,000 docs. The main
reason to run 3 on t5-large is the doubt in the summary: t5-large has only 1.33x more key
dimensions (4,096 vs 3,072), so we expect the same collapse.

### Experiments 1-3: one-shot DOME

`runs/dome_upstream_edit.sh` takes the model, settings folder and layer windows from the
environment (defaults are the t5-base ones, so the t5-base runs are unchanged):

```bash
cd ~/projects/GR/model_editing/runs
export GR=$PWD/../data/output/t5-large-release
export DATA=$PWD/../data/nq320k_release   # the model's own data (section 0)
export COMMON=$PWD/dome_upstream_t5large_common
export WINDOWS="L14-18"            # add the located window if it differs, e.g. "L14-18 La-e"
run() { mkdir -p "$1/logs"; ./dome_upstream_edit.sh "$@" > "$1/logs/main.log" 2>&1; }
run dome_upstream_t5large_100docs   100   dev2 before   # 'before' scores the unedited model
run dome_upstream_t5large_1000docs  1000  dev2
run dome_upstream_t5large_10000docs 10000 all
```

Same settings as t5-base: upstream hyper-parameters, `--sample_from dev2` for 100 and 1,000 docs
(only new docs that have NQ test queries), `all` for 10,000 (only about 1,800 new docs have one),
100-beam constrained evaluation on dev1 and on the dev2 queries of the edited docs.

Results go in `<run>/edit_<window>/eval.json` and `<run>/eval_before.json`.

### Experiments 4-5: sequential DOME

`dome_sequential.py` defaults to the t5-base model, settings and cache, so pass all three:

```bash
cd ~/projects/GR/model_editing
LARGE="--model_path data/output/t5-large-release --data_dir data/nq320k_release \
       --hparams runs/dome_upstream_t5large_common/hp_L14-18.json \
       --cache_dir runs/dome_upstream_t5large_common/stats"
seq_run() { mkdir -p "runs/$1/logs"; .venv/bin/python dome_sequential.py --run_dir "runs/$1" "${@:2}" \
            --save_final > "runs/$1/logs/main.log" 2>&1; }
seq_run dome_seq_t5large_10x100            $LARGE --rounds 10 --docs_per_round 100 --sample_from dev2
seq_run dome_seq_t5large_10x100_refreshcov $LARGE --rounds 10 --docs_per_round 100 --sample_from dev2 --refresh_cov
```

Same seed (0) as on t5-base; the docs differ because the release has different new docs. Per round: 1,000 dev1
queries and all edited docs so far at 10 beams; at the end: full sets at 100 beams.

To follow them in `runs/watch.py`, add the two names to `SEQ` and a guess to `GUESS_ROUND`.

## 3. What to compare (t5-base results to beat or match)

Unedited t5-base: old docs R@1 0.607 / R@10 0.829. Unedited t5-large release: 0.730 / 0.872 (500-query check).
Different splits (section 0): compare trends, not exact numbers.

| Experiment | Metric | t5-base, layers 0-4 | Paper / README (t5-large) |
|---|---|---|---|
| 1 (100 docs) | new docs R@1 / R@10 | 0.653 / 0.832 | 0.723 / 0.762 (README) |
| | old docs R@1 (before -> after) | 0.607 -> 0.573 | 0.698 -> 0.681 (README) |
| | edit requests correct after update | 99.95% | – |
| 2 (1,000 docs) | new docs R@1 / R@10 | 0.275 / 0.518 | "slight decline" (Fig. 6) |
| | old docs R@1 | 0.574 | – |
| | requests correct | 71% | – |
| 3 (10,000 docs) | new docs R@1 / R@10 | 0.000 / 0.003 | 0.686 / 0.880 if Table 2 is one update of 10% |
| | old docs R@1 | 0.602 | 0.692 (Table 2) |
| | requests correct | 3% | – |
| 4 (10 x 100, C₀ fixed) | final old R@1 / R@10 | 0.000 / 0.002 | not in paper |
| | final new docs R@1 / R@10 | 0.025 / 0.047 | |
| | earlier rounds' requests still correct (round 10) | 5.4% | |
| 5 (10 x 100, C₀ refreshed) | final old R@1 / R@10 | 0.012 / 0.044 | not in paper |
| | final new docs R@1 / R@10 | 0.060 / 0.099 | |
| | earlier rounds' requests still correct (round 10) | 18.1% | |

Also record, as on t5-base: edit requests per run (expected close to t5-base's 3,829 /
38,478 / 383,708, since they depend on docs and docIDs, but the release has its own docs, docIDs
and a better model, so fewer tokens may start out wrong), the update norm ‖Δ‖_F per
layer (in the logs and `layers.jsonl`), and seconds per round.

Questions the t5-large runs answer:
1. Does 100-doc DOME match the README on t5-large (i.e. is the t5-base forgetting a
   model-size effect)?
2. Does the extra width delay the collapse at 1,000 and 10,000 docs, as the 1.33x more dimensions
   would allow at most?
3. Does sequential DOME still collapse on the bigger model, and does refreshing C₀ help more there?

## 4. Not to forget

- Separate `stats/` cache per model (section 1).
- The edit scripts copy themselves into each run folder; keep that for provenance.
- Always pair `data/output/t5-large-release` with `data/nq320k_release`. With our `nq320k` the
  docIDs are wrong and every number is meaningless, without any error message.
- Do not use our paused checkpoints (`t5-large-dome-gr/epoch*`) for results.
- 24 GB GPU: t5-large 100-beam evaluation runs (500 queries in about 70 s); editing has not been
  tried yet. If anything runs out of memory, lower `--batch_size` of `scripts/evaluate.py` (default 4), not the beams.
