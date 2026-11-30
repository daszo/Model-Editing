# Research plan: editing findings from LLMs, tested on generative retrieval

Status: 2026-11-18. This is the research going forward. It replaces the
streaming-DOME-vs-MOSE direction in `notes/research-directions.md`. That note
stays as background and literature check.

Related: `notes/dome-results.md` (reproduction numbers),
`notes/mose-why-it-fails.md` (why the rotation cannot reach DOME's targets),
`papers/GoldenLayers_2602.20207.pdf`, `papers/DOME_2603.02773.pdf`,
`papers/MOSE_2601.07873.pdf`.

---

## Where things stand

I have not been able to reproduce the DOME results (Zhang et al., 2026) so far.
The released code crashes at the editing step. After fixing it, the method does
learn some of the new documents: with a tuned λ, Recall@10 on new documents goes
from 0.003 to 0.148 after one round of 1,000 documents, while Recall@10 on the
original documents drops only from 0.804 to 0.778. The paper reports 0.880 on
new documents, though. Part of this gap is probably my implementation. The
released code edits a single layer per docID position, whereas the paper
(Eq. 11) spreads each update over five layers, so what I ran is not quite the
method as described.

> Provenance: `runs/lambda_sweep_round1/results.json`, keys `base_test` and
> `selected.dome` (λ = 3,000, test queries, n = 1,000 old / 881 new, 10 beams).
> Command and git SHA `7449422` (dirty tree) are in that file's `provenance`
> block. The run was launched as `runs/lambda_sweep_20261029` and the folder
> was renamed later; see `runs/README.md`.

MOSE (Xu et al., 2026) does not learn the new documents at all in this setup,
whatever λ I use. The likely reason is that MOSE can only rotate the weights,
and the targets DOME produces are 1.4 to 1.85 times longer than the model's
current outputs, which a rotation cannot reach.

> Provenance: same file, `selected.mose` (λ = 10): new-document R@10 0.008.
> The length-ratio argument is in `notes/mose-why-it-fails.md`.

I have asked Zihan for the updated code and will try MOSE with smaller targets
spread over several layers, as is done in its own paper.

## Research questions

I have decided on two possible directions for this research: Option A or
Option B.

**Main RQ.** Do layer-localization and edit-application findings from LLM
knowledge editing transfer to model editing in generative retrieval (GR; Tay et
al., 2022)?

**RQ1 (core).** Do golden layers (Datta et al., 2026) exist in GR models, and
can Layer Gradient Analysis (LGA) identify them without performing edits?

- RQ1a: Does a single fixed decoder layer achieve editing performance that is
  statistically indistinguishable from, or close to, editing each query at its
  own optimal layer?
- RQ1b: Does the golden layer selected on a small proxy set of edits (10%)
  generalize to unseen edits (90%)?
- RQ1c: Does LGA select layers that match or exceed DOME's patching-based layer
  selection and random selection, at lower cost than a brute-force layer sweep?
- RQ1d: Does editing a single golden layer match the editing performance of
  DOME's default multi-layer block (layers 14 to 18 in the paper)?
- RQ1e: Does the layer that maximizes edit success also preserve retrieval on
  the original corpus, or do the two objectives select different layers?

**RQ2, Option A.** In sequential editing, does cycling edits across the top-k
golden layers reduce degradation compared to repeatedly editing a single layer?

- RQ2a: Does repeatedly editing a single golden layer degrade editing
  performance and retrieval on the original corpus as the number of edit rounds
  increases?
- RQ2b: Does cycling edits across the top-k golden layers retain earlier edits
  and original-corpus retrieval better than fixed-layer editing after N rounds?
- RQ2c: Does cycling lower per-round edit success, since edits are applied to
  layers other than the single best one?
- RQ2d: How does the effect of cycling change with the number of cycled
  layers k?

**RQ2, Option B.** Does MOSE outperform DOME's additive edit operator, and how
does this depend on edit batch size?

- RQ2a: Does the editing performance of DOME's additive operator decrease as the
  number of edits per batch increases?
- RQ2b: At a fixed batch size, does MOSE achieve higher edit success and
  original-corpus retrieval than DOME's additive operator?
- RQ2c: At which batch size, if any, does the better-performing operator switch
  from MOSE to the additive operator, or the reverse?
- RQ2d: How much additional edit time does MOSE require per batch compared to
  the additive operator, relative to its performance difference?

**Test bed.** DOME on T5-base or T5-large (Raffel et al., 2020), depending on my
correspondence with Zihan, on NQ (Kwiatkowski et al., 2019), and also MS MARCO
(Nguyen et al., 2016) if T5-large is used. Baselines: original DOME and
incremental fine-tuning (cf. Mehta et al., 2023).

**Future work.** Gradient-based delta generation, DocID-structure effects,
prefix interference, DocID-aware editors.

## Open decision and timeline

I have cut down the research questions quite a bit; however, I have a hard time
deciding between the two options. I would like to do Option B, as I have
already invested time in it. However, because I have early signs that MOSE's
rotation might not work in this setup, it may be wise to pivot to Option A. To
be sure that Option B does not work, I can implement MOSE's residual generation
and layer selection to verify it would not work and base my decision on that.

I would also really like to finish the research before applying to the master
in April, so that I can include it in my motivation. I am not sure whether that
is feasible with my hardware. I looked at the WWW 2027 workshops (submission
4 January, decision 1 February), but I am not sure that is realistic, as I work
part-time on this research. The next option is SIGIR 2027 (abstract 14 January,
paper 21 January, decision 5 April). That gives me roughly two and a half extra
weeks; since the decision comes after April, I would post the paper on arXiv so
I can refer to it in my application.

Questions I am putting to my supervisor:

- Which option, A or B, would you prioritize?
- Is a WWW workshop or a SIGIR submission more realistic for this scope?
- Would it be possible to get access to UvA compute resources for this project?

---

## Metrics

Every run follows one results layout, so RQ1, both RQ2 options and the baselines
all produce the same records and one report covers them all.

### What gets logged

**Per query (`items.jsonl`).** This is the source of truth. RQ1a needs each
query's own best layer and a paired test, which averages cannot provide.

| Field | Meaning |
|---|---|
| `qid`, `docid` | query and its gold docID |
| `split` | `edit` (pseudo-queries fed into the edit), `proxy` / `test` (10% / 90% of new docs, RQ1b), `held_new` (real NQ queries for new docs, never edited), `init` (queries for original docs) |
| `method` | `dome_additive`, `mose`, `finetune_incr`, `no_edit` |
| `layers` | list of edited decoder layers |
| `selector` | `sweep`, `lga`, `patching` (DOME's), `random`, `dome_default`, `cycle_k` |
| `round`, `batch_size`, `lambda`, `seed` | experimental axes |
| `gold_rank` | rank of the gold docID in the beam (null if outside it); R@1, R@10 and MRR@10 are derived from it |
| `gold_tok_acc` | teacher-forced docID token accuracy: the GR equivalent of the paper's Rewrite Accuracy, and continuous, so it breaks ties between layers |
| `gold_logprob` | teacher-forced log-probability of the gold docID |
| `agree_base` | top-1 docID equals the unedited model's top-1 (`init` queries only) |

**Per layer, per edit (`layers.jsonl`).** `lga_score`, `patching_score`,
`residual_before`, `residual_after`, `rel_weight_change` (‖ΔW‖/‖W‖). The last
three are already logged by `lambda_sweep.py`.

**Per run (`metrics.jsonl` + `run.json`).** Averages with `n` and SEM, edit
seconds, selector seconds (LGA vs. sweep vs. patching), peak GPU memory, plus
command, git SHA and log paths.

### Headline metrics

| Name | Definition | Paper analogue | Used by |
|---|---|---|---|
| **Edit success** | R@1, R@10 and `gold_tok_acc` on `edit` queries | Rewrite Acc. | RQ1 (layer choice), RQ2c, B-RQ2a/b |
| **New-doc retrieval** | R@1, R@10 and MRR@10 on `held_new` | Rephrase Acc. | everything; headline number |
| **Original-corpus retrieval** | R@10 and MRR@10 on `init`, plus `agree_base` rate | Locality | RQ1e, RQ2a/b, B-RQ2b |
| **Retention** | at round r: new-doc R@10 for each earlier round s < r; forgetting = best − current, averaged over earlier rounds | (none) | Option A RQ2a/b/d |
| **Cost** | edit seconds per batch and per doc; selector seconds | (none) | RQ1c, B-RQ2d |
| **Overall** | mean of min-max-normalised edit success, new-doc and original-corpus metrics | Overall | summary only, computed in the report |

Dropped: Portability and Fluency. They have no meaningful docID counterpart.

### Statistics

- **RQ1a.** Oracle = each query at its own best layer by `gold_tok_acc`, ties
  broken by `gold_logprob`. Golden = the best single fixed layer. Report both
  means ± SEM, the gap, and a paired test (paired t-test and Wilcoxon) per
  query. Datta et al. use an unpaired two-sided t-test; the paired test is
  stricter and fits the data.
- **RQ1b.** Fixed-seed 10/90 split of the new docs. Report whether the proxy's
  golden layer equals the test set's, and the test-set gap between them.
- **RQ1c/e.** Spearman correlation between layer rankings: LGA vs. sweep,
  patching vs. sweep, and edit-success ranking vs. original-corpus ranking.
- Three seeds where a run costs less than an hour. Single-seed numbers are
  marked as such.

### Design points to settle before running

1. **Single vs. batched edits for RQ1a.** Datta et al. edit one fact at a time,
   so each query has a well-defined optimal layer. DOME edits 1,000 docs in one
   batched update. Doing the per-query layer sweep with single-doc edits on a
   subset (e.g. 200 docs × 12 t5-base decoder layers = 2,400 edits) matches the
   paper. A batched sweep answers a different question.
2. **Layer numbering.** The paper's block 14–18 is for T5-large (24 decoder
   layers). The current t5-base runs edit layers 6–9 of 12. RQ1d compares
   against whichever block the chosen model uses, stated in `run.json`.
3. **Split hygiene.** `proxy` and `test` divide the new *documents*. `held_new`
   queries never enter an edit, as before.
