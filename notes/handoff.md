# Handoff: t5-large DOME runs (written 2026-12-28 13:30 UTC)

**Update 31 Dec: the live-process and queue tables below are out of date.** Queue h finished; results are in report
section 27, which also lists the four seed runs that are live now.

For the next agent picking up the t5-large DOME / MOSE work. Results live in `notes/t5-large-results-report.md`
(sections 11–26 cover 21–28 Dec); this file is only the state of play and how to carry on.

## Where the code is

- Branch `worktree-todo-runs` of `model_editing`, worktree `.claude/worktrees/todo-runs` (symlinks `data`, `.venv`, `runs`,
  `GR` point to the main checkout). Last commit at handoff: see `git log -1` (report + this file).
- **Not pushed.** Claude's push is blocked by the auto-mode check; the user pushes:
  `git -C ~/projects/GR/model_editing push -u origin worktree-todo-runs`
- Upstream DOME: new code `272b294` (= `e8e8481`, identical tree; upstream rewrote history on 28 Dec), exported to
  `runs/dome_code_e8e8481`. `~/projects/GR/DOME` is still checked out at the old `5f6d2bc`. Scripts choose a DOME copy with
  `DOME_DIR` / `DOME_SHA`.

## What is live right now

No other Claude agent is running (ListAgents: none). Live processes, all on the one 3090:

| PID | What | Started by | Notes |
|---|---|---|---|
| 205142 | `dome_sequential.py` run `dome_e8e8481_seq_t5large_cfg_blocks_B_to10000` (round 41 of 100 at 13:00 UTC) | queue g | ~25–45 min per round |
| 205039 | queue g: `runs/code_todo_2026-12-27g/queues/t5large_todo_queue.sh` (code `1718398`) | Claude | will be stopped by the watcher |
| 226455 | watcher `runs/code_todo_2026-12-28h/queues/stop_B_to10000_at50.sh` | Claude, detached (`setsid`, parent 1) | output `runs/stop_B_to10000_at50.out` |
| 8716 | `tail -f runs/t5large_todo_queue.log` | the user's terminal (7 days old) | harmless |

What the watcher does, automatically, once `ROUND 50/100` is logged (~17:45 UTC 28 Dec; `round_weights/round050.pt` is
written before that line):
1. kills queue g (205039), then the run (205142);
2. writes `END dome_e8e8481_seq_t5large_cfg_blocks_B_to10000 … rc=stopped-by-request-after-round-50` to
   `runs/t5large_todo_queue.log` and adds the name to `runs/t5large_todo_queue.done`;
3. starts queue h from `runs/code_todo_2026-12-28h` (code `46ddfd0`), which runs the jobs below in order.

**Check after ~18:00 UTC 28 Dec:** `tail -3 runs/t5large_todo_queue.log` should show `QUEUE START … code 46ddfd0…` and
`START dome_e8e8481_seq_t5large_10x100_cfg_L0-18_mom5000`. If the watcher died: do steps 1–3 by hand (the script is short).

## Queue h, in order (report section 26 has the reasons and the reading rules fixed in advance)

| # | Run | Layers | λ | update_scale | ETA |
|---|---|---|---|---|---|
| 1 | `dome_e8e8481_seq_t5large_10x100_cfg_L0-18_mom5000` | 0–18 fixed | 5,000 | 1.75 | ~8 h, to ~02:00 29 Dec |
| 2 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.0` | 14–18 fixed | 7,000 | 1.0 | ~6 h each |
| 3 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom300_scale1.75` | 14–18 fixed | 300 | 1.75 | |
| 4 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom7000_scale1.75` | 14–18 fixed | 7,000 | 1.75 | |
| 5 | `dome_e8e8481_seq_t5large_10x100_L14-18_mom400000_scale1.0` (paper's Eq. 8 literally) | 14–18 fixed | 400,000 | 1.0 | 2–5 done ~02:00 31 Dec |
| 6 | `dome_e8e8481_seq_t5large_cfg_blocks_B_to10000_round50_full` (`rescore_at`, full-set scores of round 50) | – | – | – | ~1h10m |
| 7 | `dome_e8e8481_seq_t5large_10x100_cfg_overlap_2_6_10_14` | 2–6/6–10/10–14/14–18 | 7,000 | 1.75 | ~6–8 h |
| 8 | `dome_e8e8481_seq_t5large_10x100_cfg_overlap_3_7_11` | 3–7/7–11/11–15 | 7,000 | 1.75 | ~6–8 h |
| 9 | `dome_e8e8481_seq_t5large_10x100_cfg_blocks_B_reversed` | 12–16/7–11/2–6 | 7,000 | 1.75 | ~6–8 h |

All: 10 × 100 on the same 1,000 docs as every sequential run, DOME `e8e8481`, covariance refreshed every round, 100 beams.

## How the queue works (read before touching it)

- Each queue runs from a `git archive` export (`runs/code_todo_<date><letter>/`, commit in `CODE_SHA`, also in every
  `run.json`). Its job list is `<export>/queues/t5large_todo_jobs.txt`, **re-read before every job**: edit that file to
  reorder or remove pending jobs, and make the same edit in the repo's `queues/t5large_todo_jobs.txt` and commit.
- A job is `name function args`; the queue runs `function name args`. Functions live in the queue script
  (`seq_new`, `seq_run`, `rescore`, `rescore_at`, `golden`, `oneshot`, `oneshot_new`, `mose_new`). A running bash queue
  cannot pick up new functions or code: for new code, commit, export a new `code_todo_*` folder, and start a new queue from it;
  it blocks on `runs/t5large_todo_queue.lock` until the current queue exits (stop the old queue's pending jobs, or kill it
  between jobs, so both don't run the same list).
- Done list `runs/t5large_todo_queue.done` (failed jobs are marked done too; the rc is in the log). Log
  `runs/t5large_todo_queue.log`. Watch a run: `./exp tail <run name> -w`.
- Disk: 39 GB free at handoff; sequential runs save round weights (each ~100–300 MB).

## When the runs finish: what to write up

1. **Section 24** (B beyond 1,000 docs): replace the interim round-41 tables with rounds up to 50, add the full-set round-50
   scores from job 6, rerun the forgetting curve:
   `.venv/bin/python retention_after_edit.py runs/dome_e8e8481_seq_t5large_10x100_cfg_blocks_B runs/dome_e8e8481_seq_t5large_cfg_blocks_B_to10000`
2. **Section 26** results: per-round tables (new R@1/R@10, old R@1, earlier edits correct, largest update, |δ|, share that
   arrives, on target) from each run's `metrics.jsonl` / `layers.jsonl`, and the forgetting curve per run. Apply the reading
   rule written there (decided before the results): report all four sensitivity runs, pick none.
3. Update the summary (section 20), findings (21) and `notes/repro-status.md`.
4. Every number needs command, git SHA and log path; generate tables from the run files, never from memory (a from-memory
   draft had wrong numbers on 27 Dec).

## Standing instructions from the user (also in memory)

- t5-large only; every score at 100 beams, per round too.
- Only run what was asked; propose extra runs, don't queue them unasked. Never start training/editing runs without asking.
- Every DOME edit run records edit vector sizes (|δ|, share that arrives, update norms).
- Don't write or offer to write emails; give the points.
- `DOME.py` and `notes/paper.md` are read-only; `MOSE.py` untouched this session.
- Type hints on every new variable (`.claude/scripts/typecheck.py`); verify with `.claude/scripts/check.sh`.

## Open items (not started; need the user's decision)

- Retraining baseline with real queries for new docs (ours used pseudo-queries only, 0.554 vs the paper's 0.693; section 25
  row 6). ~4 days of GPU; real queries would have to come from the original NQ320k split.
- Their 200 / 300 / 500 configs (README rows) are unrun.
- Limitations to fix later (section 24): uneven weighting of the new-doc score after round 10; no earlier-edit checks for
  rounds 1–10 in resumed runs; forgetting measured on one seed and one schedule.
- Idea, untested: add the keys of earlier rounds' edits to the covariance so later rounds protect them (section 24b).
- The user will email the DOME authors (section 25 has the points; extension results are not to be shared before a preprint).

## Hooks

The user reported hooks failing on 28 Dec. Tested here with sample payloads: `python-check`, `explanation-gate`,
`protect-baseline`, `evidence-gate`, `protect-artifacts` all exit 0 and `jq` is installed, so the failure was not reproduced
in this worktree. Worth checking the main checkout's `.claude/settings.json` and the hook output the user sees.
Note: the header comment of `.claude/hooks/python-check.sh` still says this machine has no torch and no GPU; that is
outdated (CLAUDE.md: this checkout is the server).
