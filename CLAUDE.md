# Model-Editing (DOME to MOSE)

Research repo. DOME edits T5 decoder FFN weights to add new documents to a
generative-retrieval index. The project extends it with MOSE so the edit
survives a stream of rounds instead of one shot. Read `notes/research-directions.md`
for the claim under test and `notes/diagnostic-plan.md` for the build plan
before proposing MOSE work.

Current direction (2026-11-18): `notes/research-plan.md`. It tests whether golden
layers (Datta et al., 2026) transfer to GR (RQ1), then either layer cycling
(Option A) or MOSE vs. additive edits by batch size (Option B). Its Metrics section
is the results layout every new run follows.

## This checkout is the server

This is the home lab server: `data/`, `GR/`, `runs/`, the project `.venv`
(torch, transformers) and one 3090. Code here can be imported, smoke-tested
and run. Use `.venv/bin/python`; the system `python3` has no torch.

IMPORTANT: a metric, a retrieval score or "it works" is reportable only when a
run on this machine actually produced it, with its command, git SHA and log
path. Anything written but not executed is "unrun": say so and name the command
that would run it. Short smoke tests are fine to run; long runs need asking
(see Long runs).

## Verify with

```bash
.claude/scripts/check.sh   # syntax, upstream fidelity, line endings, type hints
```

That is the whole local loop. It proves the code parses, not that it is correct.

## Layout

The original DOME.py was a 2,828-line monolith. It is now split: everything the
two methods share lives in `util/`, and each entry point holds only what is
unique to it.

| Path | Role |
| ------------------------------ | ---------------------------------------------- |
| `MOSE.py` | The contribution. 530 lines of method plus its wiring. |
| `DOME.py` | Entry point only: which editor, which update. |
| `util/editor.py` | `T5DocIDDOME`, the shared edit machinery. |
| `util/pipeline.py` | `run()`, the pipeline both entry points call. |
| `util/hparams.py` | `T5DocIDEditHyperParams`, including the MOSE fields. |
| `util/covariance.py` | `CovarianceManager`. |
| `util/model.py` | `ModelAndTokenizer`. |
| `util/cli.py` | Argument parsing and initialization. |
| `util/data.py` | Loading and interleaving edit requests. |
| `util/persistence.py` | Saving the edited model. |
| `util/workers.py` | Two multiprocessing workers. See dead code below. |
| `util/nethook.py` | Upstream activation hooks. Not a Claude Code hook. |
| `notes/paper.md` | Transcript of the source papers. Read-only. |
| `notes/repro-status.md` | Runbook and current state. Update when state changes. |
| `notes/research-directions.md` | Lit check and the argument. |
| `notes/diagnostic-plan.md` | Spec for the streaming diagnostic. |

The pristine upstream DOME.py is preserved at `778cb53` and is the reference
the `util/` modules are checked against. Restore it with
`git checkout 778cb53 -- DOME.py`.

MOSE.py is the contribution now; there is no longer a DOME-to-MOSE diff to
read. Keep MOSE.py that way: nothing belongs in it that is not MOSE. Anything
both methods need goes in `util/`.

`MOSE.py`, `DOME.py` and the `util/` modules are CRLF upstream. Keep them CRLF
or the diff shows every line as changed.

## Python style

Every variable carries a type hint, along with every function parameter and
return type. Where Python has no inline annotation syntax (loop targets,
`with` targets, tuple unpacking), pre-declare the name above the statement.

Enforced as a ratchet by `.claude/scripts/typecheck.py`: only new and changed
lines are checked, so the pre-existing backlog stays baselined. The nine
extracted `util/` modules are diffed against the upstream `778cb53:DOME.py`,
so inherited lines stay quiet; `MOSE.py` and `DOME.py` are checked whole,
because after the split both contain nothing but their own new code.

Never retrofit annotations onto inherited DOME lines. There are 372 of them
and they are not this project's code. Run
`.claude/scripts/typecheck.py --all <file>` to see the backlog deliberately.

## Experiment integrity

- Changing an eval, a metric, a docID trie or an edit/test query split changes
  the experiment. Never do it to make a number look better, and flag it
  explicitly when it is the actual task.
- Test queries are never fed into an edit. That leak invalidates the result and
  is invisible in the output.
- Every reported number needs the command, the git SHA and the log path that
  produced it. No provenance, no number.
- Record runs with `/experiment-log` so results stay attributable.

## Run layout and viewing

Every experiment script writes the `runlib.py` layout (`run.json`,
`metrics.jsonl`, `items.jsonl`, `layers.jsonl`, `logs/main.log`) under
`runs/<name>/`, and per-query metrics come from `gr_metrics.evaluate_items`.
After launching anything, tell the user `./exp tail <name> -w`. See
`notes/results-viewer.md`.

## Long runs

Full training is roughly 4.5 days on the 3090 and the pipeline needs about
85 GB free. Never start a training or editing run without asking first.
`GR/training.py` has no resume: a crash restarts from epoch 0.

## The edit entry point, and what changed about it

Upstream `main()` called `editor.apply_docid_edit(...)` with seven keyword
arguments and unpacked two values. No such method ever existed, so stage 3
raised `AttributeError` as shipped and MOSE was unreachable.

`util/pipeline.py::run()` replaced that call with an `apply_edit` callable, so
each entry point now names its own stage 3: `DOME.py` calls `apply_dome_edit`,
`MOSE.py` calls `apply_mose_edit`. **This changed DOME's behaviour.** It now
reaches the additive update instead of crashing, and that path has never been
executed. Treat the first DOME run as unvalidated, not as a known baseline.

`notes/diagnostic-plan.md` still repeats the old wrong name when it says round
chaining is just repeated calls. It has not been corrected.

## Dead code

`layer_keys_targets_worker` and `z_vector_worker` in `util/workers.py`, 364
lines, are called by nothing. They were already unreferenced in the upstream
DOME.py. The `--use_multiprocessing` flag is parsed and recorded in the saved
run metadata (`util/persistence.py:90`), but no code branches on it, so setting
it changes nothing except what the metadata claims happened. Kept rather than
deleted, since removing upstream code is a research decision.

## Uncommitted upstream fixes

`notes/repro-status.md` lists four fixes to `GR/*` and `DOME.py` made on
2026-08-31 that are still uncommitted and live only on the server. Do not
assume this checkout reflects them.
