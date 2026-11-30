---
name: mose-port
description: Port one MOSE component into MOSE.py, keeping it readable as the contribution and the change verifiable.
---

Port the component named in $ARGUMENTS. One component per pass. If the request
covers several, do the first and say what remains.

**1. Read the spec before the code.** Find the component in `notes/paper.md`.
Quote the equation or algorithm step you are implementing, and its section, in
your response. If the transcript does not cover it, fetch the paper and say so.
Do not start from an idea of what MOSE does.

**2. Find the seam.** The shared machinery is `T5DocIDDOME` in
`util/editor.py:27`, whose additive stage 3 is `apply_dome_edit`
(`util/editor.py:1129`), with `CovarianceManager` in `util/covariance.py:22`
and the pipeline in `util/pipeline.py:21`. MOSE subclasses the editor:
`T5DocIDMOSE` in `MOSE.py:30`, entry point `apply_mose_edit` (`MOSE.py:436`),
rotation solved in `_compute_mose_rotation` (`MOSE.py:324`).

Name the methods you will touch and what each currently does, then say where
the new behaviour attaches. Prefer overriding in `T5DocIDMOSE` to editing
`util/editor.py`: anything you change there changes DOME too.

Chaining rounds means calling the edit entry again with the previously edited
model. Note that MOSE writes each position group into the model as soon as its
rotation is solved, because rotations compose multiplicatively and summing them
would leave the product non-orthogonal.

**3. Check the plan against the diagnostic.** `notes/diagnostic-plan.md` sets
the streaming protocol this work is measured under. It still names the method
`apply_docid_edit`, which never existed; the real entry is `apply_mose_edit`.
Do not copy the wrong name. If your approach conflicts with the protocol, raise
that before writing code.

**4. Put MOSE code in `MOSE.py`.** That file is the contribution and should
read as nothing but MOSE. Anything both methods need belongs in `util/`. Keep
CRLF and match the surrounding style.

`DOME.py` and `util/` are editable, but treat `util/` with care: it is the
upstream DOME implementation, `check.sh` verifies it still matches
`778cb53:DOME.py`, and a change there silently changes the DOME baseline you
are comparing against. If a component genuinely needs a shared change, say so
explicitly rather than folding it in.

**5. Verify what can be verified here.** Run `.claude/scripts/check.sh`: syntax,
upstream fidelity, line endings, type hints. Then read your own diff and
confirm every hunk belongs to this component.

**6. Report honestly.** Nothing in this checkout runs: no torch, no GPU, no
`data/`. State that the change is unrun, give the exact command the user would
run on the server to exercise it, and say what result would confirm or refute
the component working.

**7. Get a second opinion.** For anything touching the edit arithmetic, the
preservation constraint or the eval, use the `paper-faithfulness` subagent to
check the implementation against the paper in a fresh context, and act on what
it finds before calling the port done.
