# DOME reproduction — status & runbook

Last updated: 2026-08-31. Nothing is running; no stage has been started.

## Where things stand

**Done and verified**

- `data/nq320k/` fully prepared by `prepare_nq320k.py` (source: `dqmis/NQ320K-NCI`).
  - `corpus1.json` 99,650 docs · `corpus2.json` 10,000 docs (the held-out "new" docs)
  - `train1.json` 298,643 pairs · `train2.json` 8,730 · `dev.json`/`dev1.json` 6,036
  - `train1.json.qg.json` 996,500 pseudo-query pairs (99,650 docs x 10, docids 0..99,649)
  - `train2.json.qg.json` 100,000 pairs (10,000 docs x 10, docids 99,650..109,649)
  - Pseudo-queries were re-verified after the forced shutdown on 2026-08-31: valid JSON,
    exactly 10 per doc, contiguous docids, no blanks, no leftover `.tmp`. Complete.
- Models in `../huggingface/`: `bert-base-uncased`, `t5-large`, `doc2query-t5-base-msmarco`.
- Seven modules that the repo imports but never shipped were reconstructed in an earlier
  session: `GR/util/io.py`, `GR/Dataset/NewNQDataset.py`, `GR/genre/trie.py`,
  `GR/eval/eval.py`, `util/nethook.py`, `dsets/knowns.py`, `layer_stats.py`.

**Not started** — no `corpus_vectors_*`, no `corpus_docids_rq_*`, no checkpoints, no `Edit/`.

## Fixes applied 2026-08-31 (uncommitted; see `git diff`)

1. **`GR/get_docid.py`** — used to emit only `corpus_docids_rq_1`, but `get_knowns.py`
   reads `_1` **and** `_2`. Now does both in one run: fits the RQ quantizer on corpus1,
   then *encodes* corpus2 with those same codebooks (refitting would give new documents
   an inconsistent codebook). Corpus1's random collision-digits are passed forward as
   `reserved` so corpus2 cannot be handed a docID corpus1 already owns.
   Also: overflow (an RQ code with >128 docs, which upstream silently maps to digit 0 and
   thereby duplicates a docID) now prints an explicit warning, and the uniqueness check
   runs across the concatenated corpus. Smoke-tested on 300+20 synthetic docs:
   320 docIDs, 0% duplication, `corpusids[global_docid]` invariant holds.
2. **`DOME.py`** — `main()` never passed `epoch_path`, so a missing GR checkpoint only
   *warned* and DOME would have edited a raw pretrained t5-large that has never seen a
   docID, producing meaningless numbers. Added `--gr_checkpoint`
   (default `data/output/t5-large-rq-ckpts/34.pt`), passed it through, and made a missing
   checkpoint raise. Repointed `--model_name` to `../huggingface/t5-large` and the four
   data files to `Edit/data/`.
3. **`GR/get_knowns.py`** — `Edit/data/` does not exist in the repo, so every write failed
   after all the work was done; `write_json` now creates it. Replaced two list rebuilds
   inside 100k-iteration loops with a set. Smoke-tested: emits all 7 files DOME reads.
4. **`GR/get_vectors.py`** — pad to longest-in-batch instead of always 500 tokens (same
   embeddings, much less wasted compute); dropped a `.squeeze()` that breaks when the
   final batch holds exactly one document.

Line endings: `DOME.py`, `GR/get_knowns.py`, `GR/get_vectors.py` are CRLF upstream and
were kept CRLF. `GR/get_docid.py` is LF upstream.

## Before starting: grow the disk

Currently 65 GB with ~18 GB free; a full run needs ~85 GB on top of what is used.
Target **150 GB**. `sda1` already fills the disk, so: grow the virtual disk, then
`growpart /dev/sda 1` and `resize2fs /dev/sda1`.

| item | size |
| --- | --- |
| `corpus_vectors_1/2.json` | ~5 GB |
| 10 x t5-large checkpoints | 28 GB |
| DOME edited model + covariance cache | ~4 GB |

## Run order

```bash
cd ~/projects/DOME
./.venv/bin/python GR/get_vectors.py          # 1a: BERT-embed 109,650 docs
./.venv/bin/python GR/get_docid.py            # 1b: emits corpus_docids_rq_1 AND _2
./.venv/bin/accelerate launch --mixed_precision bf16 GR/training.py \
    --epochs 35 --eval_interval 5             # 1c: -> 34.pt, 7 checkpoints
./.venv/bin/python GR/get_knowns.py           # 2:  writes Edit/data/*.json
./.venv/bin/python DOME.py                    # 3:  the editing
```

`--epochs 35` lands the final checkpoint exactly on the `34.pt` DOME expects.

## Watch for

- **GPU memory.** 24 GB total; AdamW fp32 on 770M params is ~12.4 GB before activations.
  Use `accelerate launch --mixed_precision bf16` (plain `Accelerator()` defaults to fp32).
  If batch 128 OOMs, drop to `--batch_size 64`. Confirm in the first minutes of Stage 1c.
- **Step rate.** 1.39M samples/epoch at batch 128 = ~10.9k steps/epoch, ~381k steps for
  35 epochs. At ~1 s/step that is ~4.5 days. Unmeasured on this 3090 — watch the first
  100 steps and extrapolate before committing the week.
- **`training.py` has no resume.** A crash at epoch 40 restarts from epoch 0 with the
  checkpoint sitting unused. Open item: add resume (load newest `.pt`, restore epoch and
  scheduler position) before kicking off the long run.

## Open decisions

- [ ] Grow disk to 150 GB
- [ ] Add resume-from-checkpoint to `GR/training.py` (recommended, not yet done)
- [ ] Commit the four fixes above (currently uncommitted working-tree changes)

## 2026-11-30: folder move, upstream DOME rewrite, dev2 fix, queued runs

- Layout is now `~/projects/GR/{model_editing (this repo), DOME (upstream), MOSE}`;
  `GR/huggingface` symlinks to `~/projects/huggingface`.
- `GR/DOME` was reset to upstream `5f6d2bc` (force-pushed rewrite: `dome/` package + `scripts/`).
  Its `data/nq320k/` symlinks to this repo's data. Results always go to `runs/` here.
- **dev2 fix.** `prepare_nq320k.py` dropped the 1,794 NQ dev queries of the new docs. Added
  `data/nq320k/dev2.json` (1,794 q, 1,770 docs) and the line to the script. dev1 and train1/2,
  qg, docids verified against the raw `dqmis/NQ320K-NCI` files. Note: NCI orders docs by
  popularity, so the "last 10,000" new docs are the rarest docs (same rule as upstream
  `split_data.py`).
- t5-base `34.pt` converted to HF format: `data/output/t5-base-rq-ckpts/hf_34/`.
- Queue `runs/dome_upstream_queue.sh`: upstream DOME on t5-base, 100 / 1,000 / 10,000 docs,
  layers 0-4 and 6-10; then t5-large training via `train_gr_accum.py` (upstream recipe,
  batch 128 x 8 accumulation, bf16, resume) into `data/output/t5-large-dome-gr/`.
  Watch: `python3 runs/dome_progress.py -w`.
- `runs/dome_upstream_t5base_100docs_train2test/` is superseded (train2 used as test set).

## 2026-12-27: t5-large only, 100 beams, new DOME commit, sequential runs

- All work is t5-large; every score at 100 beams. Results, commands and run names: `notes/t5-large-results-report.md`
  (sections 11 – 23 for 21 – 27 Dec).
- Upstream DOME commit `e8e8481` (25 Dec: `update_scale`, per-size configs, train2 eval) is exported to
  `runs/dome_code_e8e8481`; `~/projects/GR/DOME` is still at `5f6d2bc`. Scripts pick a DOME copy with `DOME_DIR`/`DOME_SHA`.
- Queue: `queues/t5large_todo_queue.sh` reads `queues/t5large_todo_jobs.txt`, runs from a `git archive` export
  (`runs/code_todo_*`, commit in `CODE_SHA`), serialised by `runs/t5large_todo_queue.lock`; log `runs/t5large_todo_queue.log`.
- Running from 27 Dec 21:24 UTC (commit `1718398`): B with the new settings continued to 10,000 docs or until it breaks,
  then 10 × 100 overlapping blocks (2–6/6–10/10–14/14–18 and 3–7/7–11/11–15) and B reversed (12–16/7–11/2–6).
- 2026-12-28: upstream rewrote `e8e8481` as `272b294` (identical tree) and added two README-only commits (`8a822bb`,
  `c1f98d8`). No code or config change; no rerun needed. `tests/test_parallel_editor.py` is still missing upstream.
- 2026-12-31: all runs queued on 28 Dec finished (report section 27). Running since 09:14 UTC: seeds 1 and 2 of B and fixed
  14–18 at λ 7,000 / `update_scale` 1.75 (queue code `5aa276e`, log `runs/t5large_todo_queue.log`).
