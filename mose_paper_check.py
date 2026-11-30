"""Option B go/no-go: does MOSE learn new documents when run as its paper specifies?

Question (notes/research-plan.md, "Open decision"): our earlier MOSE port fed
DOME's z-vectors into one rotation per docID position and learned nothing
(held-out learn R@10 <= 0.013 at every lambda). That port differs from MOSE in
three ways. This script removes them, one switch each:

  * residual generation: targets in the residual stream at the last edited
    layer, 25 steps, lr 0.1, clamp 0.75 x ||h||, weight decay 0.5 (Eq. 24)
  * layer selection: Eq. 22 anchor + neighbours, residual spread (z - h)/(L - i)
  * batch size: batches of --batch_docs docs edited one after another

Everything else is the round-1 lambda-sweep protocol (lambda_sweep.py), so the
numbers line up with runs/lambda_sweep_round1: same docs, same held-out
pseudo-queries (learn), same C_init validation queries (retain), same rule
(max (learn R@10 + retain R@10) / 2 on validation only), test queries scored
once for the selected config. DOME at --dome_lam is rerun in this harness as
the reference, from the same cache format.

Writes the standard layout (runlib.py): run.json, metrics.jsonl, items.jsonl,
layers.jsonl. View with `./exp tail <run>` / `./exp show <run>`.
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch

from common import ModelAndTokenizer, T5DocIDEditHyperParams, expand_requests_to_targets
from gr_metrics import evaluate_items
from lambda_sweep import apply_lambda, build_cache, doc_of, retention_set, split_requests
from MOSE import MOSEPaperSpec, T5DocIDMOSE
from run_stream import (N_INIT_DOCS, build_trie, load_docids, load_model, log, make_hparams, read_json,
                        set_seed)
from runlib import Run
from util import nethook


def parse_list(s: str, cast: Any) -> List[Any]:
    return [cast(x) for x in s.split(",") if x.strip()] if s else []


def main() -> None:
    ap: argparse.ArgumentParser = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", default="runs/dome_mose_10rounds_lambda100")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--holdout_pq", type=int, default=2)
    ap.add_argument("--n_retain", type=int, default=1000)
    ap.add_argument("--n_efficacy", type=int, default=1000)
    ap.add_argument("--lams", default="0,1500,15000,150000", help="MOSE lambda; paper default 15000")
    ap.add_argument("--batch_docs", default="1000,100", help="docs per rotation batch, edited sequentially")
    ap.add_argument("--modes", default="select,fixed",
                    help="select = Eq. 22 per position; fixed = --fixed_layers for every position")
    ap.add_argument("--fixed_layers", default="7,8,9")
    ap.add_argument("--candidate_layers", default="", help="Eq. 22 candidates; empty = all 12")
    ap.add_argument("--n_probe", type=int, default=64)
    ap.add_argument("--z_steps", type=int, default=25, help="Eq. 24 steps (official 25)")
    ap.add_argument("--z_lr", type=float, default=0.1, help="Eq. 24 lr (official 0.1)")
    ap.add_argument("--dome_lam", type=float, default=3000.0, help="DOME reference; <0 to skip")
    ap.add_argument("--beams", type=int, default=10)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--max_docs", type=int, default=0, help="smoke: first N docs of the round")
    ap.add_argument("--n_preserve", type=int, default=0,
                    help="smoke: C0 from this many preserve queries, cached under out_dir")
    args: argparse.Namespace = ap.parse_args()

    stream_dir: Path = Path(args.stream_dir)
    out_dir: Path = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run: Run = Run.start(out_dir, kind="mose_paper_check", argv=sys.argv, config=vars(args),
                         question="Option B go/no-go: MOSE with its own residual generation and layer selection",
                         logs=["logs/main.log"])
    cfg: Dict[str, Any] = read_json(stream_dir / "config.json")
    set_seed(cfg["seed"])
    log(f"MOSE PAPER CHECK round {args.round} -> {out_dir}")

    # ---- data: identical to lambda_sweep.py ----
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
    val_sets: Dict[str, List[Dict[str, Any]]] = {
        "learn": parts["held"],
        "retain": retention_set(stream_dir, args.n_retain, cfg["seed"]),
        "efficacy": eff_pool[:args.n_efficacy],
    }
    test_sets: Dict[str, List[Dict[str, Any]]] = {
        "test_new": test_new,
        "test_init": read_json(stream_dir / "data" / "init_test_round.json"),
    }
    sets_all: Dict[str, List[Dict[str, Any]]] = {**val_sets, **test_sets}
    name: str
    items: List[Dict[str, Any]]
    for name, items in sets_all.items():
        i: int
        for i, it in enumerate(items):
            it["qid"] = f"{name}:{i}"
    log(f"{len(docs)} docs, {len(edit_reqs)} edit requests | "
        + ", ".join(f"{k} {len(v)}" for k, v in sets_all.items()))

    # ---- model, editor, originals of every decoder wo ----
    mt: ModelAndTokenizer = load_model(cfg)
    docids: Dict[int, List[str]] = load_docids()
    hp: T5DocIDEditHyperParams = make_hparams(cfg, stream_dir)
    if args.n_preserve:
        hp.mom2_n_samples = args.n_preserve
        hp.covariance_cache_dir = str(out_dir / "cache" / "covariance")
    editor: T5DocIDMOSE = T5DocIDMOSE(hp)
    trie: Any = build_trie(mt, docids, list(range(N_INIT_DOCS)) + docs)
    n_layers: int = mt.model.config.num_decoder_layers
    originals: Dict[str, torch.Tensor] = {}
    layer: int
    for layer in range(n_layers):
        wn: str = f"{hp.decoder_module_tmp.format(layer)}.weight"
        originals[wn] = nethook.get_parameter(mt.model, wn).detach().clone()

    def restore() -> None:
        with torch.no_grad():
            k: str
            w: torch.Tensor
            for k, w in originals.items():
                nethook.get_parameter(mt.model, k).copy_(w)

    # C (preserved-key statistic) for every layer any config may edit, on the UNEDITED model.
    # Computing it lazily mid-edit would describe a partly rotated model and be cached for good.
    run.phase("C0", note="preserved-key statistics on the unedited model")
    t_c0: float = time.time()
    c0_layers: List[int] = sorted(set((parse_list(args.candidate_layers, int) or list(range(n_layers)))
                                      + parse_list(args.fixed_layers, int)))
    li: int
    for li, layer in enumerate(c0_layers):
        run.phase("C0", done=li, total=len(c0_layers), note=f"layer {layer} (cached layers finish instantly)")
        editor.precompute_mose_covariances(mt, [layer], hp.covariance_data_file)
    log(f"C0 ready for all candidate layers  [{time.time() - t_c0:.0f}s]")

    base_top1: Dict[str, str] = {}

    def score(sets: Dict[str, List[Dict[str, Any]]], tag: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        res: Dict[str, Dict[str, Any]] = {}
        s: str
        its: List[Dict[str, Any]]
        for s, its in sets.items():
            agg: Dict[str, Any]
            rows: List[Dict[str, Any]]
            agg, rows = evaluate_items(mt, trie, docids, its, args.beams, args.eval_batch,
                                       base_top1=base_top1 or None)
            res[s] = agg
            run.metrics(tag, s, agg)
            run.items([{**tag, "split": s, **r} for r in rows])
        return res

    # ---- base (no edit) ----
    run.phase("base eval")
    t0: float = time.time()
    base_tag: Dict[str, Any] = {"method": "no_edit", "config": "no_edit", "round": args.round}
    base_res: Dict[str, Dict[str, Any]] = {}
    s: str
    for s, items in sets_all.items():
        agg0: Dict[str, Any]
        rows0: List[Dict[str, Any]]
        agg0, rows0 = evaluate_items(mt, trie, docids, items, args.beams, args.eval_batch)
        base_res[s] = agg0
        run.metrics(base_tag, s, agg0)
        run.items([{**base_tag, "split": s, **r} for r in rows0])
        r0: Dict[str, Any]
        for r0 in rows0:
            base_top1[r0["qid"]] = r0["top1"]
    log(f"base: " + " | ".join(f"{k} R@10 {v.get('R@10', 0):.4f}" for k, v in base_res.items())
        + f"  [{time.time() - t0:.0f}s]")

    # ---- configs ----
    lams: List[float] = parse_list(args.lams, float)
    bds: List[int] = parse_list(args.batch_docs, int)
    modes: List[str] = parse_list(args.modes, str)
    candidates: List[int] = parse_list(args.candidate_layers, int) or list(range(n_layers))
    configs: List[Tuple[str, float, int, str]] = [("mose_paper", lam, bd, mode)
                                                  for mode in modes for bd in bds for lam in lams]
    if args.dome_lam >= 0:
        configs.insert(0, ("dome", args.dome_lam, len(docs), "dome_default"))
    results: List[Dict[str, Any]] = []
    (out_dir / "cache" / "dome").mkdir(parents=True, exist_ok=True)

    ci: int
    conf: Tuple[str, float, int, str]
    for ci, conf in enumerate(configs):
        method: str
        lam: float
        bd: int
        mode: str
        method, lam, bd, mode = conf
        cname: str = f"{method}|{mode}|lam{lam:g}|bd{bd}"
        tag: Dict[str, Any] = {"method": method, "config": cname, "mode": mode, "lambda": lam,
                               "batch_size": bd, "round": args.round}
        run.phase("edit", done=ci, total=len(configs), note=cname)
        log(f"=== config {ci + 1}/{len(configs)}: {cname}")
        restore()
        t0 = time.time()
        if method == "dome":
            targets_all: List[Dict] = expand_requests_to_targets(edit_reqs)
            cache: Dict[int, Dict[str, Any]] = build_cache(editor, mt, targets_all, out_dir / "cache" / "dome")
            dome_orig: Dict[str, torch.Tensor] = {
                f"{hp.decoder_module_tmp.format(e['layer'])}.weight":
                    originals[f"{hp.decoder_module_tmp.format(e['layer'])}.weight"] for e in cache.values()}
            st: Dict[str, Any] = apply_lambda(editor, mt, "dome", lam, cache, dome_orig, hp.covariance_data_file)
            lname: str
            lst: Dict[str, Any]
            for lname, lst in st.items():
                run.layers([{**tag, "batch": 0, "layer": int(lname[5:]), **lst}])
        else:
            hp.mom2_update_weight = lam
            hp.preserve_lambda = 1.0
            spec: MOSEPaperSpec = MOSEPaperSpec(
                select_layers=(mode == "select"), fixed_layers=parse_list(args.fixed_layers, int),
                candidate_layers=candidates, n_probe=args.n_probe,
                v_num_grad_steps=args.z_steps, v_lr=args.z_lr)
            b: int
            for b, start in enumerate(range(0, len(docs), bd)):
                chunk: Set[int] = set(docs[start:start + bd])
                tg: List[Dict] = expand_requests_to_targets(
                    [r for r in edit_reqs if doc_of(r["case_id"]) in chunk])
                run.phase("edit", done=ci, total=len(configs),
                          note=f"{cname} batch {b + 1}/{(len(docs) + bd - 1) // bd}")
                info: List[Dict[str, Any]] = editor.apply_mose_paper_edit(mt, tg, hp.covariance_data_file, spec)
                e: Dict[str, Any]
                for e in info:
                    pl: Dict[str, Any]
                    for pl in e["per_layer"]:
                        run.layers([{**tag, "batch": b, "position": e["position"], "layers": e["layers"],
                                     "eq22_scores": e["eq22_scores"], **e["z"],
                                     "z_gap_before": e["z_gap_before"], "z_gap_after": e["z_gap_after"], **pl}])
        edit_s: float = time.time() - t0
        run.metric(**tag, split="-", metric="edit_seconds", value=edit_s, n=len(docs))
        run.phase("eval", done=ci, total=len(configs), note=cname)
        ev: Dict[str, Dict[str, Any]] = score(val_sets, tag)
        objective: float = (ev["learn"]["R@10"] + ev["retain"]["R@10"]) / 2
        run.metric(**tag, split="val", metric="objective", value=objective, n=None)
        results.append({"conf": conf, "tag": tag, "objective": objective, "eval": ev})
        log(f"[{cname}] learn R@10 {ev['learn']['R@10']:.4f} | retain R@10 {ev['retain']['R@10']:.4f} | "
            f"efficacy R@10 {ev['efficacy']['R@10']:.4f} | objective {objective:.4f}  [edit {edit_s:.0f}s]")

    # ---- selected config per method, scored once on test ----
    run.phase("test")
    head: List[str] = []
    meth: str
    for meth in sorted({r["conf"][0] for r in results}):
        best: Dict[str, Any] = max([r for r in results if r["conf"][0] == meth], key=lambda r: r["objective"])
        log(f"[{meth}] SELECTED {best['tag']['config']} (objective {best['objective']:.4f}); scoring test")
        restore()
        c: Tuple[str, float, int, str] = best["conf"]
        if c[0] == "dome":
            cache = build_cache(editor, mt, expand_requests_to_targets(edit_reqs), out_dir / "cache" / "dome")
            dome_orig = {f"{hp.decoder_module_tmp.format(e2['layer'])}.weight":
                         originals[f"{hp.decoder_module_tmp.format(e2['layer'])}.weight"] for e2 in cache.values()}
            apply_lambda(editor, mt, "dome", c[1], cache, dome_orig, hp.covariance_data_file)
        else:
            hp.mom2_update_weight = c[1]
            spec = MOSEPaperSpec(select_layers=(c[3] == "select"), fixed_layers=parse_list(args.fixed_layers, int),
                                 candidate_layers=candidates, n_probe=args.n_probe,
                v_num_grad_steps=args.z_steps, v_lr=args.z_lr)
            for start in range(0, len(docs), c[2]):
                chunk = set(docs[start:start + c[2]])
                editor.apply_mose_paper_edit(mt, expand_requests_to_targets(
                    [r for r in edit_reqs if doc_of(r["case_id"]) in chunk]), hp.covariance_data_file, spec)
        test_tag: Dict[str, Any] = {**best["tag"], "selected": True}
        tev: Dict[str, Dict[str, Any]] = score(test_sets, test_tag)
        log(f"[{meth}] TEST test_new R@10 {tev['test_new']['R@10']:.4f} | test_init R@10 "
            f"{tev['test_init']['R@10']:.4f}")
        head.append(f"{meth}: new R@10 {tev['test_new']['R@10']:.3f}, init {tev['test_init']['R@10']:.3f}")
    run.headline(" | ".join(head))
    run.finish()
    log("MOSE PAPER CHECK DONE")


if __name__ == "__main__":
    main()
