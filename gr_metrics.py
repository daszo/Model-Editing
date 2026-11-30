"""Per-query GR evaluation: the metrics in notes/research-plan.md, section "Metrics".

`evaluate_items` returns the aggregate (same keys as run_stream.evaluate, plus
SEMs and the teacher-forced metrics) and one row per query, so per-query
analyses (oracle layer, paired tests, proxy/test splits) can be computed later
from items.jsonl without re-running anything.

Per query:
  gold_rank     rank of the gold docID in constrained beam search (None = not in beam)
  top1          the top-1 docID string (for agree_base and error analysis)
  gold_tok_acc  teacher-forced: fraction of gold docID tokens that are the argmax
                (the GR equivalent of Rewrite Accuracy in Datta et al. 2026); unconstrained
  gold_logprob  teacher-forced log-probability of the full gold sequence incl. EOS
  agree_base    top1 equals the unedited model's top1 (only when base_top1 is given)
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from run_stream import gold_ids


def _mean_sem(xs: Sequence[float]) -> Tuple[float, float]:
    n: int = len(xs)
    if n == 0:
        return 0.0, 0.0
    m: float = sum(xs) / n
    if n < 2:
        return m, 0.0
    var: float = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def evaluate_items(
        mt: Any,
        trie: Any,
        docids: Dict[int, List[str]],
        items: List[Dict[str, Any]],
        num_beams: int,
        batch_size: int,
        base_top1: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Constrained beam search + teacher forcing for every item.

    Args:
        items: {"query", "docid", optional "qid"}; qid defaults to the list index
        base_top1: qid -> top1 docID string of the unedited model, for agree_base

    Returns:
        (aggregate dict, per-query rows)
    """
    if not items:
        return {"n": 0}, []
    model: Any = mt.model
    tok: Any = mt.tokenizer
    eos: int = tok.eos_token_id
    pad: int = tok.pad_token_id
    ks: List[int] = [k for k in (1, 10, 100) if k <= num_beams]
    rows: List[Dict[str, Any]] = []

    def allowed(_batch_id: int, sent: torch.Tensor) -> List[int]:
        return trie.get(sent.tolist())

    start: int
    for start in range(0, len(items), batch_size):
        batch: List[Dict[str, Any]] = items[start:start + batch_size]
        enc: Any = tok([b["query"] for b in batch], padding=True, truncation=True,
                       max_length=32, return_tensors="pt").to(model.device)
        golds: List[Tuple[int, ...]] = [gold_ids(mt, docids[b["docid"]]) for b in batch]

        with torch.no_grad():
            out: torch.Tensor = model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_length=10, num_beams=num_beams, num_return_sequences=num_beams,
                early_stopping=False, prefix_allowed_tokens_fn=allowed,
            )
            L: int = max(len(g) for g in golds)
            labels: torch.Tensor = torch.full((len(batch), L), -100, dtype=torch.long, device=model.device)
            j: int
            g: Tuple[int, ...]
            for j, g in enumerate(golds):
                labels[j, :len(g)] = torch.tensor(g, device=model.device)
            logits: torch.Tensor = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                         labels=labels).logits.float()
            logp: torch.Tensor = F.log_softmax(logits, dim=-1)

        out_rows: List[List[int]] = out.view(len(batch), num_beams, -1).tolist()
        b: int
        for b in range(len(batch)):
            gold: Tuple[int, ...] = golds[b]
            rank: Optional[int] = None
            top1: Optional[str] = None
            beam_i: int
            seq: List[int]
            for beam_i, seq in enumerate(out_rows[b]):
                toks: List[int] = [t for t in seq[1:] if t != pad]
                if eos in toks:
                    toks = toks[:toks.index(eos) + 1]
                if beam_i == 0:
                    top1 = tok.decode(toks, skip_special_tokens=False)
                if rank is None and tuple(toks) == gold:
                    rank = beam_i + 1
            n_tok: int = len(gold)
            gold_t: torch.Tensor = torch.tensor(gold, device=model.device)
            lp: float = logp[b, torch.arange(n_tok), gold_t].sum().item()
            body: int = n_tok - 1 if gold[-1] == eos else n_tok
            acc: float = (logits[b, :body].argmax(-1) == gold_t[:body]).float().mean().item() if body else 0.0
            qid: str = str(batch[b].get("qid", start + b))
            row: Dict[str, Any] = {"qid": qid, "docid": batch[b]["docid"], "gold_rank": rank, "top1": top1,
                                   "gold_tok_acc": acc, "gold_logprob": lp}
            if base_top1 is not None and qid in base_top1:
                row["agree_base"] = float(top1 == base_top1[qid])
            rows.append(row)

    agg: Dict[str, Any] = {"n": len(rows)}
    k: int
    for k in ks:
        m, s = _mean_sem([1.0 if r["gold_rank"] is not None and r["gold_rank"] <= k else 0.0 for r in rows])
        agg[f"R@{k}"], agg[f"R@{k}_sem"] = m, s
    m, s = _mean_sem([1.0 / r["gold_rank"] if r["gold_rank"] else 0.0 for r in rows])
    agg[f"MRR@{num_beams}"], agg[f"MRR@{num_beams}_sem"] = m, s
    m, s = _mean_sem([r["gold_tok_acc"] for r in rows])
    agg["tok_acc"], agg["tok_acc_sem"] = m, s
    m, s = _mean_sem([r["gold_logprob"] for r in rows])
    agg["logprob"], agg["logprob_sem"] = m, s
    agree: List[float] = [r["agree_base"] for r in rows if "agree_base" in r]
    if agree:
        m, s = _mean_sem(agree)
        agg["agree_base"], agg["agree_base_sem"] = m, s
    return agg, rows
