# Why MOSE learns nothing here when the paper reports good results

Written 2026-10-29, after the round-1 lambda sweep.

## The observation

At every lambda tried, MOSE barely learns the new documents, including at
lambda = 0, where it ignores preservation entirely:

- Its best held-out learn R@10 is 0.013, against DOME's 0.270.
- It moves the outputs at most 7 % of the way to the z-vector targets.

Provenance:
- Command: `bash runs/lambda_sweep_round1/launch.sh`
- Code: HEAD 7449422 plus the uncommitted diff, snapshotted in `runs/lambda_sweep_round1/code/`
- Log: `runs/lambda_sweep_round1/sweep.log`
- Data: `runs/lambda_sweep_round1/results.json`

## The short answer

It is mostly the setup, not the layers on their own. The MOSE paper uses its
rotation in a very different regime from ours. Our `MOSE.py` takes stages 1–2
from DOME (the targets) and stage 3 from MOSE (the rotation update), by design:
"the DOME method with the MOSE model editing". That combination is what breaks.

## Paper vs our port

| | MOSE paper / official code | Our MOSE.py |
|---|---|---|
| **Edits per rotation** | 1 (4,000 sequential rotations), or batches of 10 or 100 (paper Tables 1, 2, 9, 10) | **9,000 per layer, in one rotation** |
| **How big a change the target asks for** | Limited to **0.75×** the hidden-state norm (`clamp_norm_factor: 0.75`, `v_weight_decay: 0.5` in `../MOSE/hparams/MOSE/llama3-8b.yaml`) | No limit: the change is **1.1–1.5×** the current output (see the check below) |
| **Layers per edit** | 5 adjacent layers (`layers: [4,5,6,7,8]` for LLaMA3); the paper picks a layer by Eq. 22 and edits it plus two neighbours. Each layer takes only part of the change: `resid = z_targets / max(1, len(layers) - i)` (`../MOSE/easyeditor/models/mose/mose_main.py:144`) | **1 layer per docID position** (DOME's position→layer map, layers 6–9), which has to take the whole change |
| **Where the target lives** | The residual stream at the last edited layer, after 25 optimisation steps at lr 0.1 | The output of `wo`, after DOME's 300 steps at lr 0.5 |
| **Width of the rotated space** | 4,096 (LLaMA3-8B) | 768 (T5-base) |
| **Task** | Change one fact: one (subject → object) pair per edit | Teach a whole new docID code: 4 tokens × 9 queries × 1,000 docs |

## Target vs current output: the check

Cached z-vector targets *v* compared with the current outputs *W0·k*.

Source: an inline Python check on
`runs/lambda_sweep_round1/cache/pos{0,3}.pt` and the `wo` weights of
`data/output/t5-base-rq-ckpts/34.pt`. It was not saved as a script.

| layer | mean ‖W0·k‖ | mean ‖v‖ | mean ‖v − W0·k‖ | cos(v, W0·k) |
|---|---|---|---|---|
| 6 | 208 | 384 | 312 | 0.53 |
| 9 | 368 | 519 | 402 | 0.62 |

DOME's targets ask for outputs 1.4–1.85× longer than now and about 50–58° away.
A rotation keeps every output the same length, and one shared rotation has to
turn 9,000 different outputs. So it cannot get near these targets, whatever
lambda is.

The MOSE clamp is defined against the residual-stream norm, not the `wo`
output norm. The 0.75× vs 1.1–1.5× comparison is therefore indicative, not
like-for-like. The direction of the gap is clear either way.

## How the regimes differ

**In the paper:** each rotation makes a small, capped change, for one or a few
facts, spread over five layers, in a 4,096-wide space. Then the next rotation
starts fresh. A small rotation can do that, and it is why MOSE's
norm-preserving property comes almost for free there.

**Here:** one rotation has to absorb about 9,000 large changes at once, in one
768-wide layer, with no cap.

## On "is it the layers?"

Half right. Layers 6–9 are a reasonable choice for T5-base. The difference is
less about *which* layers than about *how many per edit*. MOSE spreads each
edit over five layers, and DOME puts each position on exactly one.

The official repo ships a T5 config, `../MOSE/hparams/MOSE/t5-3B.yaml`, but it
is for plain fine-tuning (`alg_name: "FT"`), not MOSE. So no published MOSE
result exists for T5 or for generative retrieval.

## What this does and does not show

"MOSE doesn't work for document integration" is too strong based on this run.
What we have shown is narrower: **MOSE's rotation fed with DOME's targets, at
DOME's batch size, does not learn.**

To give MOSE a fair chance, match it to its paper on three things:

1. **Cap the targets**, MOSE-style: limit the change to 0.75× the norm, with
   weight decay.
2. **Spread each position over several layers**, each taking part of the
   change (`resid / (L − i)`).
3. **Use smaller batches**, e.g. one rotation per 10–100 docs, applied one
   after another, instead of one rotation for all 1,000.

Each of these changes the method, so they are design decisions, not fixes.

A cheap first signal is possible from the existing cache in about 15 minutes:
shrink the cached targets toward the current outputs,
`V' = W0·K + α(V − W0·K)`, re-solve MOSE, and see whether learn R@10 goes up at
all. If it stays near zero even with small targets, MOSE is probably a dead end
in this setting. (Not run yet.)
