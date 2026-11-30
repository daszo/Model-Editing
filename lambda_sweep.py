"""Lambda sweep for DOME and MOSE on one streaming round (round 1 of a run_stream split).

Why: the 10-round run at the repo default lambda = 100 showed DOME forgetting
C_init (R@10 0.80 -> 0.04) and MOSE learning almost nothing (slice R@10 0.007).
Lambda weighs the preserved-key term against the edit keys in both updates, so
it is tuned here before the streaming comparison is rerun.

How: round 1 edits the unedited model, and DOME applies all position updates
at the end, so its z-vectors and keys do not depend on lambda. They are
computed ONCE and cached; every lambda then costs one solve per layer and one
evaluation. MOSE writes each layer's rotation before computing the next
position's z-vectors, so its later z-vectors would shift slightly with lambda.
The sweep solves MOSE from the same base-model cache instead ("parallel"
MOSE), which is flagged in the output.

Selection never sees test queries:
  * learning  = R@10 on pseudo-queries held out of the edit (the last
                --holdout_pq of each doc's 10); the edit uses doc text + the rest
  * retention = R@10 on train1 queries of C_init that are neither in the C0
                preserve set nor in dev
  * efficacy  = R@10 on a sample of the edit inputs themselves (diagnostic only)
The rule, fixed before any result: maximise (learning + retention) / 2.
Only the selected lambda per method is then scored on the real test queries
(round-1 test slice + the per-round C_init dev subset).
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch

from run_stream import (DATA, N_INIT_DOCS, build_trie, evaluate, load_docids, load_model, log,
                        make_hparams, provenance, read_json, set_seed, write_json)
from common import ModelAndTokenizer, T5DocIDEditHyperParams, expand_requests_to_targets
from util import nethook
from MOSE import T5DocIDMOSE


def doc_of(case_id: str) -> int:
    """`doc123` / `pq123_4` -> 123."""
    return int(case_id[3:] if case_id.startswith("doc") else case_id[2:].split("_")[0])


def split_requests(requests: List[Dict[str, Any]], holdout: int, pseudo_num: int,
                   ) -> Dict[str, List[Dict[str, Any]]]:
    """Edit requests minus the held-out pseudo-queries, plus the held-out set itself."""
    edit: List[Dict[str, Any]] = []
    held: List[Dict[str, Any]] = []
    req: Dict[str, Any]
    for req in requests:
        cid: str = req["case_id"]
        if cid.startswith("pq") and int(cid.split("_")[1]) >= pseudo_num - holdout:
            held.append({"query": req["query"], "docid": doc_of(cid)})
        else:
            edit.append(req)
    edit_texts: Set[str] = {r["query"].strip().lower() for r in edit}
    held = [h for h in held if h["query"].strip().lower() not in edit_texts]
    return {"edit": edit, "held": held}


def retention_set(stream_dir: Path, n: int, seed: int) -> List[Dict[str, Any]]:
    """train1 queries (C_init docs) outside both the C0 preserve set and dev."""
    preserve: List[Dict[str, Any]] = read_json(stream_dir / "data" / "preserve.json")
    dev: List[Any] = read_json(DATA / "dev.json")
    excluded: Set[str] = {p["prompt"].strip().lower() for p in preserve}
    excluded |= {str(row[0]).strip().lower() for row in dev}
    train1: List[Any] = read_json(DATA / "train1.json")
    pool: List[Dict[str, Any]] = [{"query": str(row[0]), "docid": int(row[1])} for row in train1
                                  if str(row[0]).strip().lower() not in excluded]
    random.Random(seed).shuffle(pool)
    return pool[:n]


def build_cache(editor: T5DocIDMOSE, mt: ModelAndTokenizer, targets: List[Dict], cache_dir: Path,
                ) -> Dict[int, Dict[str, Any]]:
    """z-vectors (V) and wo-input keys (K) per position, on the current (unedited) model."""
    cache: Dict[int, Dict[str, Any]] = {}
    groups: Dict[int, List[Dict]] = editor._group_targets_by_position(targets)
    position: int
    group: List[Dict]
    for position, group in sorted(groups.items()):
        path: Path = cache_dir / f"pos{position}.pt"
        layer: int = editor._get_layer_for_position(position)
        if path.exists():
            cache[position] = torch.load(path)
            log(f"cache hit: position {position} (layer {layer}), {cache[position]['V'].shape[1]} targets")
            continue
        t0: float = time.time()
        z: List[Optional[torch.Tensor]]
        failed: List[int]
        z, failed = editor._compute_z_vectors_batch(mt=mt, targets=group, target_layer=layer, position=position)
        valid: List[Dict] = [group[i] for i in range(len(group)) if z[i] is not None]
        zs: List[torch.Tensor] = [v for v in z if v is not None]
        keys: List[torch.Tensor] = editor._extract_key_vectors_batch(
            mt=mt, targets=valid, layer_idx=layer, position=position)
        # Both methods must see the same keys; check MOSE's extractor agrees on a few.
        mose_keys: List[torch.Tensor] = editor._extract_mose_key_vectors_batch(
            mt=mt, targets=valid[:4], layer_idx=layer, position=position)
        j: int
        for j in range(len(mose_keys)):
            if not torch.allclose(keys[j].flatten().float(), mose_keys[j].flatten().float().cpu(),
                                  rtol=1e-3, atol=1e-4):
                raise RuntimeError(f"DOME and MOSE keys differ at position {position}, target {j}")
        entry: Dict[str, Any] = {
            "layer": layer,
            "V": torch.stack([v.flatten().float().cpu() for v in zs], dim=1),
            "K": torch.stack([k.flatten().float().cpu() for k in keys], dim=1),
            "n_failed": len(failed),
        }
        torch.save(entry, path)
        cache[position] = entry
        log(f"cached position {position} (layer {layer}): {len(zs)} z-vectors, {len(failed)} failed "
            f"[{time.time() - t0:.0f}s]")
    return cache


def apply_lambda(editor: T5DocIDMOSE, mt: ModelAndTokenizer, method: str, lam: float,
                 cache: Dict[int, Dict[str, Any]], originals: Dict[str, torch.Tensor],
                 cov_file: str) -> Dict[str, Any]:
    """Restore the base weights, solve every layer at `lam`, write the new weights."""
    hp: T5DocIDEditHyperParams = editor.hparams
    hp.mom2_update_weight = lam
    hp.preserve_lambda = 1.0
    model: Any = mt.model
    with torch.no_grad():
        name: str
        w0: torch.Tensor
        for name, w0 in originals.items():
            nethook.get_parameter(model, name).copy_(w0)

    new_weights: Dict[str, torch.Tensor] = {}
    stats: Dict[str, Any] = {}
    position: int
    entry: Dict[str, Any]
    for position, entry in sorted(cache.items()):
        layer: int = entry["layer"]
        zs: List[torch.Tensor] = list(entry["V"].T)
        ks: List[torch.Tensor] = list(entry["K"].T)
        wname: str = f"{hp.decoder_module_tmp.format(layer)}.weight"
        if method == "dome":
            upd: Dict[str, torch.Tensor] = editor._compute_weight_update(
                mt=mt, layer_idx=layer, z_vectors=zs, key_vectors=ks)
            new_weights[wname] = originals[wname] + upd[wname]
        else:
            cov: torch.Tensor = editor._get_mose_covariance(mt=mt, layer_idx=layer, cov_data_file=cov_file)
            rot: Dict[str, torch.Tensor] = editor._compute_mose_rotation(
                mt=mt, layer_idx=layer, z_vectors=zs, key_vectors=ks, cov=cov)
            new_weights[wname] = rot[wname]
        W0: torch.Tensor = originals[wname].float()
        W1: torch.Tensor = new_weights[wname].float().to(W0.device)
        K: torch.Tensor = entry["K"].to(W0.device)
        V: torch.Tensor = entry["V"].to(W0.device)
        before: float = torch.linalg.matrix_norm(V - W0 @ K).item()
        after: float = torch.linalg.matrix_norm(V - W1 @ K).item()
        stats[f"layer{layer}"] = {
            "residual_before": before, "residual_after": after, "residual_drop": 1 - after / before,
            "rel_weight_change": (torch.linalg.matrix_norm(W1 - W0) / torch.linalg.matrix_norm(W0)).item(),
        }
    with torch.no_grad():
        wn: str
        w: torch.Tensor
        for wn, w in new_weights.items():
            p: torch.Tensor = nethook.get_parameter(model, wn)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
    return stats


def main() -> None:
    ap: argparse.ArgumentParser = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", default="runs/dome_mose_10rounds_lambda100", help="split, C0 cache and config to reuse")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--holdout_pq", type=int, default=2, help="pseudo-queries per doc held out for validation")
    ap.add_argument("--n_retain", type=int, default=1000)
    ap.add_argument("--n_efficacy", type=int, default=1000)
    ap.add_argument("--dome_lams", default="100,1000,10000,100000,1000000,10000000")
    ap.add_argument("--mose_lams", default="0,1,10,100,1000,10000,100000")
    ap.add_argument("--beams", type=int, default=10)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--max_docs", type=int, default=0, help="smoke: only the first N docs of the round")
    args: argparse.Namespace = ap.parse_args()

    stream_dir: Path = Path(args.stream_dir)
    out_dir: Path = Path(args.out_dir)
    cache_dir: Path = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg: Dict[str, Any] = read_json(stream_dir / "config.json")
    set_seed(cfg["seed"])
    log(f"LAMBDA SWEEP round {args.round} -> {out_dir}")

    rnd: Dict[str, Any] = cfg["split"]["rounds"][args.round - 1]
    docs: List[int] = rnd["docs"][:args.max_docs] if args.max_docs else rnd["docs"]
    doc_set: Set[int] = set(docs)
    requests: List[Dict[str, Any]] = [r for r in read_json(stream_dir / "data" / f"round_{args.round:02d}_edit.json")
                                      if doc_of(r["case_id"]) in doc_set]
    test_new: List[Dict[str, Any]] = [t for t in read_json(stream_dir / "data" / f"round_{args.round:02d}_test.json")
                                      if t["docid"] in doc_set]
    parts: Dict[str, List[Dict[str, Any]]] = split_requests(requests, args.holdout_pq, cfg["pseudo_num"])
    edit_reqs: List[Dict[str, Any]] = parts["edit"]
    test_texts: Set[str] = {t["query"].strip().lower() for t in test_new}
    if any(r["query"].strip().lower() in test_texts for r in edit_reqs):
        raise RuntimeError("a test query is among the edit inputs")

    rng: random.Random = random.Random(cfg["seed"])
    eff_pool: List[Dict[str, Any]] = [{"query": r["query"], "docid": doc_of(r["case_id"])} for r in edit_reqs]
    rng.shuffle(eff_pool)
    sets: Dict[str, List[Dict[str, Any]]] = {
        "learn": parts["held"],
        "retain": retention_set(stream_dir, args.n_retain, cfg["seed"]),
        "efficacy": eff_pool[:args.n_efficacy],
    }
    targets: List[Dict] = expand_requests_to_targets(edit_reqs)
    log(f"{len(docs)} docs, {len(edit_reqs)} edit requests -> {len(targets)} targets | "
        f"learn {len(sets['learn'])}, retain {len(sets['retain'])}, efficacy {len(sets['efficacy'])}, "
        f"test_new {len(test_new)}")

    mt: ModelAndTokenizer = load_model(cfg)
    docids: Dict[int, List[str]] = load_docids()
    hp: T5DocIDEditHyperParams = make_hparams(cfg, stream_dir)
    editor: T5DocIDMOSE = T5DocIDMOSE(hp)
    trie: Any = build_trie(mt, docids, list(range(N_INIT_DOCS)) + docs)

    def score() -> Dict[str, Dict[str, float]]:
        return {k: evaluate(mt, trie, docids, v, args.beams, args.eval_batch) for k, v in sets.items()}

    results: Dict[str, Any] = {
        "provenance": provenance(sys.argv), "args": vars(args), "n_docs": len(docs),
        "n_edit_requests": len(edit_reqs), "n_targets": len(targets),
        "set_sizes": {k: len(v) for k, v in sets.items()},
        "selection_rule": "max (learn R@10 + retain R@10) / 2, validation sets only",
        "mose_variant": "parallel: all layers solved from base-model z-vectors/keys",
        "sweep": {"dome": [], "mose": []},
    }
    t0: float = time.time()
    results["base"] = score()
    log(f"base (no edit): {results['base']}  [{time.time() - t0:.0f}s]")

    cache: Dict[int, Dict[str, Any]] = build_cache(editor, mt, targets, cache_dir)
    originals: Dict[str, torch.Tensor] = {}
    position: int
    entry: Dict[str, Any]
    for position, entry in cache.items():
        wname: str = f"{hp.decoder_module_tmp.format(entry['layer'])}.weight"
        originals[wname] = nethook.get_parameter(mt.model, wname).detach().clone()

    method: str
    for method in ("dome", "mose"):
        lams: List[float] = [float(x) for x in getattr(args, f"{method}_lams").split(",")]
        lam: float
        for lam in lams:
            t0 = time.time()
            stats: Dict[str, Any] = apply_lambda(editor, mt, method, lam, cache, originals, hp.covariance_data_file)
            ev: Dict[str, Dict[str, float]] = score()
            row: Dict[str, Any] = {"lam": lam, "eval": ev, "layers": stats,
                                   "objective": (ev["learn"]["R@10"] + ev["retain"]["R@10"]) / 2,
                                   "seconds": time.time() - t0}
            results["sweep"][method].append(row)
            write_json(out_dir / "results.json", results)
            drop: float = sum(s["residual_drop"] for s in stats.values()) / len(stats)
            log(f"[{method}] lam {lam:g}: learn R@10 {ev['learn']['R@10']:.4f} | retain R@10 "
                f"{ev['retain']['R@10']:.4f} | efficacy R@10 {ev['efficacy']['R@10']:.4f} | "
                f"objective {row['objective']:.4f} | residual drop {drop:.1%}  [{row['seconds']:.0f}s]")

    # ---- the selected lambda per method, scored once on the real test queries ----
    tests: Dict[str, List[Dict[str, Any]]] = {
        "test_new": test_new, "test_init": read_json(stream_dir / "data" / "init_test_round.json")}
    sets = tests
    results["base_test"] = score()
    log(f"base test: {results['base_test']}")
    results["selected"] = {}
    for method in ("dome", "mose"):
        best: Dict[str, Any] = max(results["sweep"][method], key=lambda r: r["objective"])
        apply_lambda(editor, mt, method, best["lam"], cache, originals, hp.covariance_data_file)
        results["selected"][method] = {"lam": best["lam"], "test": score()}
        write_json(out_dir / "results.json", results)
        log(f"[{method}] SELECTED lam {best['lam']:g}: test {results['selected'][method]['test']}")
    log("SWEEP DONE")


if __name__ == "__main__":
    main()
