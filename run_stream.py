"""Streaming new-document integration: DOME vs MOSE over R sequential rounds.

The new-document collection C_new (corpus2, the 10% held out of GR training)
is split into R disjoint rounds. Each round edits the SAME model in place with
that round's documents (doc text + pseudo-queries, DOME's edit protocol), and
after every round the model is evaluated on the initial corpus and on every
round added so far. That yields the matrix A[r][s] = score on slice s after
round r, from which backward transfer and forgetting are computed.

Subcommands (one process each, so every method starts from the same checkpoint):

    prep  build the shared data split, the preserved-key statistics and the
          no-edit baseline numbers; writes <run_dir>/config.json
    edit  run one method (--method dome|mose) through all rounds
    (the report is written by stream_report.py)

Experiment-integrity rules enforced here:
  * Test queries are real NQ queries (train2.json for C_new, dev.json for
    C_init). Edits only ever see pseudo-queries and document text. Any test
    query whose exact text also appears among a round's edit inputs is dropped
    from the test set and counted in config.json.
  * The docID trie grows each round: a document becomes retrievable only after
    the round that adds it. After the last round it equals the full corpus.
  * Both methods share the data split, the preserved-key statistic C0 (one
    precomputed cache, identical bytes), the z-vector optimizer, the layers and
    lambda. The only difference is the stage-3 weight update.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO: Path = Path(__file__).resolve().parent
DATA: Path = REPO / "data" / "nq320k"
N_INIT_DOCS: int = 99650


def _load_marisa_trie() -> Any:
    """Import GR/genre/trie.py by path; putting GR/ on sys.path would shadow util/."""
    spec: Any = importlib.util.spec_from_file_location("gr_genre_trie", REPO / "GR" / "genre" / "trie.py")
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MarisaTrie


MarisaTrie: Any = _load_marisa_trie()

from common import ModelAndTokenizer, T5DocIDDOME, T5DocIDEditHyperParams, expand_requests_to_targets  # noqa: E402
from MOSE import T5DocIDMOSE  # noqa: E402


# ============================================================
# SMALL UTILITIES
# ============================================================

def log(msg: str) -> None:
    """Timestamped, flushed line for the tail-able logs."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def read_json(path: Path) -> Any:
    f: Any
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path = path.with_suffix(path.suffix + ".tmp")
    f: Any
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def docid_str(tokens: Sequence[Any]) -> str:
    """['35','83','59','114'] -> '$35$$83$$59$$114$', the format GR training used."""
    return "$" + "$$".join(str(t) for t in tokens) + "$"


def provenance(argv: List[str]) -> Dict[str, Any]:
    """Git SHA, dirty-tree fingerprint and the exact command, for every result file."""
    sha: str = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    diff: str = subprocess.run(["git", "diff", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout
    return {
        "git_sha": sha,
        "dirty": bool(diff.strip()),
        "dirty_diff_md5": hashlib.md5(diff.encode()).hexdigest() if diff.strip() else None,
        "command": " ".join([sys.executable] + argv),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# DATA SPLIT (prep)
# ============================================================

def build_split(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Write the round split, edit requests, test sets and preserved corpus.

    Everything is drawn with `cfg["seed"]` so the split is reproducible and
    shared by both methods.
    """
    rng: random.Random = random.Random(cfg["seed"])
    data_dir: Path = run_dir / "data"

    rq1: List[Any] = read_json(DATA / "corpus_docids_rq_1.json")
    rq2: List[Any] = read_json(DATA / "corpus_docids_rq_2.json")
    docids: Dict[int, List[str]] = {}
    row: Any
    for row in rq1 + rq2:
        docids[int(row[0])] = [str(t) for t in row[1]]
    collisions: int = len(docids) - len({docid_str(v) for v in docids.values()})
    log(f"docIDs loaded: {len(docids)} docs, {collisions} duplicate docID strings")
    if collisions:
        raise RuntimeError("duplicate docIDs make exact-match metrics ambiguous; refusing to run")

    corpus2: List[str] = read_json(DATA / "corpus2.json")
    train2: List[Any] = read_json(DATA / "train2.json")
    pseudo: List[Any] = read_json(DATA / "train2.json.qg.json")
    dev: List[Any] = read_json(DATA / "dev.json")
    train1: List[Any] = read_json(DATA / "train1.json")

    pseudo_by_doc: Dict[int, List[str]] = {}
    for row in pseudo:
        pseudo_by_doc.setdefault(int(row[1]), []).append(str(row[0]))
    real_by_doc: Dict[int, List[str]] = {}
    for row in train2:
        real_by_doc.setdefault(int(row[1]), []).append(str(row[0]))

    # ---- rounds: disjoint, equal-size slices of C_new ----
    new_ids: List[int] = list(range(N_INIT_DOCS, N_INIT_DOCS + len(corpus2)))
    rng.shuffle(new_ids)
    rounds: int = cfg["rounds"]
    per_round: int = len(new_ids) // rounds
    docs_per_round: int = min(per_round, cfg["docs_per_round"]) if cfg["docs_per_round"] else per_round

    round_meta: List[Dict[str, Any]] = []
    total_dropped: int = 0
    r: int
    for r in range(rounds):
        round_docs: List[int] = new_ids[r * per_round:(r + 1) * per_round][:docs_per_round]
        requests: List[Dict[str, Any]] = []
        test: List[Dict[str, Any]] = []
        g: int
        for g in round_docs:
            tokens: List[str] = docids[g]
            requests.append({"query": corpus2[g - N_INIT_DOCS], "target_docids": tokens, "case_id": f"doc{g}"})
            j: int
            q: str
            for j, q in enumerate(pseudo_by_doc.get(g, [])[:cfg["pseudo_num"]]):
                requests.append({"query": q, "target_docids": tokens, "case_id": f"pq{g}_{j}"})
            for q in real_by_doc.get(g, []):
                test.append({"query": q, "docid": g})

        # Test isolation: a test query must never be an edit input.
        edit_texts: set = {req["query"].strip().lower() for req in requests}
        kept: List[Dict[str, Any]] = [t for t in test if t["query"].strip().lower() not in edit_texts]
        dropped: int = len(test) - len(kept)
        total_dropped += dropped

        write_json(data_dir / f"round_{r + 1:02d}_edit.json", requests)
        write_json(data_dir / f"round_{r + 1:02d}_test.json", kept)
        round_meta.append({
            "round": r + 1, "docs": round_docs, "n_docs": len(round_docs),
            "n_requests": len(requests), "n_test": len(kept), "n_test_dropped_overlap": dropped,
        })
        log(f"round {r + 1}: {len(round_docs)} docs, {len(requests)} edit requests, "
            f"{len(kept)} test queries ({dropped} dropped for overlap with edit inputs)")

    # ---- initial-corpus test set (dev.json) ----
    dev_items: List[Dict[str, Any]] = [{"query": str(row[0]), "docid": int(row[1])} for row in dev]
    dev_eval: List[Dict[str, Any]] = list(dev_items)
    rng.shuffle(dev_eval)
    dev_eval = dev_eval[:cfg["n_init_eval"]] if cfg["n_init_eval"] else dev_eval
    write_json(data_dir / "init_test_full.json", dev_items)
    write_json(data_dir / "init_test_round.json", dev_eval)

    # ---- preserved corpus for K0 (knowns format), disjoint from dev ----
    dev_texts: set = {d["query"].strip().lower() for d in dev_items}
    pool: List[Any] = [row for row in train1 if str(row[0]).strip().lower() not in dev_texts]
    rng.shuffle(pool)
    pool = pool[:cfg["n_preserve"]]
    preserve: List[Dict[str, Any]] = []
    i: int
    for i, row in enumerate(pool):
        preserve.append({
            "known_id": i, "subject": str(row[0]), "prompt": str(row[0]),
            "attribute": docid_str(docids[int(row[1])]),
        })
    write_json(data_dir / "preserve.json", preserve)
    log(f"preserved corpus: {len(preserve)} train1 queries (dev queries excluded); "
        f"init test: {len(dev_eval)} per-round / {len(dev_items)} final")

    return {
        "rounds": round_meta,
        "n_test_dropped_overlap": total_dropped,
        "n_init_test_round": len(dev_eval),
        "n_init_test_full": len(dev_items),
        "n_preserve": len(preserve),
    }


# ============================================================
# MODEL, TRIE AND EVALUATION
# ============================================================

def load_model(cfg: Dict[str, Any]) -> ModelAndTokenizer:
    mt: ModelAndTokenizer = ModelAndTokenizer(
        model_name=cfg["model_name"], id_num=cfg["id_num"], epoch_path=cfg["gr_checkpoint"],
    )
    return mt


def gold_ids(mt: ModelAndTokenizer, docid_tokens: List[str]) -> Tuple[int, ...]:
    """Token ids of a docID exactly as GR training encoded its targets (ends in EOS)."""
    return tuple(mt.tokenizer.encode(docid_str(docid_tokens)))


def build_trie(mt: ModelAndTokenizer, docids: Dict[int, List[str]], active: Sequence[int]) -> Any:
    """Constrained-decoding trie over the active docIDs, as GR/training.py builds it."""
    start: int = mt.model.config.decoder_start_token_id or 0
    seqs: List[List[int]] = [[start] + list(gold_ids(mt, docids[g])) for g in active]
    return MarisaTrie(seqs)


def evaluate(
        mt: ModelAndTokenizer,
        trie: Any,
        docids: Dict[int, List[str]],
        items: List[Dict[str, Any]],
        num_beams: int,
        batch_size: int,
) -> Dict[str, float]:
    """Constrained beam search; exact docID match. Returns R@1/10/(100) and MRR@num_beams."""
    if not items:
        return {"n": 0}
    model: Any = mt.model
    tok: Any = mt.tokenizer
    eos: int = tok.eos_token_id
    pad: int = tok.pad_token_id
    ks: List[int] = [k for k in (1, 10, 100) if k <= num_beams]
    hits: Dict[int, int] = {k: 0 for k in ks}
    rr: float = 0.0

    def allowed(_batch_id: int, sent: torch.Tensor) -> List[int]:
        return trie.get(sent.tolist())

    start: int
    for start in range(0, len(items), batch_size):
        batch: List[Dict[str, Any]] = items[start:start + batch_size]
        enc: Any = tok([b["query"] for b in batch], padding=True, truncation=True,
                       max_length=32, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out: torch.Tensor = model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_length=10, num_beams=num_beams, num_return_sequences=num_beams,
                early_stopping=False, prefix_allowed_tokens_fn=allowed,
            )
        out_rows: List[List[int]] = out.view(len(batch), num_beams, -1).tolist()
        b: int
        for b in range(len(batch)):
            gold: Tuple[int, ...] = gold_ids(mt, docids[batch[b]["docid"]])
            rank: Optional[int] = None
            beam_i: int
            seq: List[int]
            for beam_i, seq in enumerate(out_rows[b]):
                toks: List[int] = [t for t in seq[1:] if t != pad]
                if eos in toks:
                    toks = toks[:toks.index(eos) + 1]
                if tuple(toks) == gold:
                    rank = beam_i + 1
                    break
            if rank is not None:
                k: int
                for k in ks:
                    if rank <= k:
                        hits[k] += 1
                rr += 1.0 / rank
    n: int = len(items)
    res: Dict[str, float] = {f"R@{k}": hits[k] / n for k in ks}
    res[f"MRR@{num_beams}"] = rr / n
    res["n"] = n
    return res


def load_docids() -> Dict[int, List[str]]:
    docids: Dict[int, List[str]] = {}
    row: Any
    for row in read_json(DATA / "corpus_docids_rq_1.json") + read_json(DATA / "corpus_docids_rq_2.json"):
        docids[int(row[0])] = [str(t) for t in row[1]]
    return docids


def make_hparams(cfg: Dict[str, Any], run_dir: Path) -> T5DocIDEditHyperParams:
    hp: T5DocIDEditHyperParams = T5DocIDEditHyperParams(
        layers=cfg["layers"],
        pseudo_num=cfg["pseudo_num"],
        covariance_cache_dir=str(run_dir / "cache" / "covariance"),
        covariance_data_file=str(run_dir / "data" / "preserve.json"),
        mom2_n_samples=cfg["n_preserve"],
        mom2_update_weight=cfg["mom2_update_weight"],
        preserve_lambda=cfg["preserve_lambda"],
        z_batch_size=cfg["z_batch_size"],
    )
    return hp


def edit_layers(editor: T5DocIDDOME, n_positions: int) -> List[int]:
    return sorted({editor._get_layer_for_position(p) for p in range(n_positions)})


# ============================================================
# SUBCOMMANDS
# ============================================================

def cmd_prep(args: argparse.Namespace) -> None:
    run_dir: Path = Path(args.run_dir)
    cfg: Dict[str, Any] = {
        "seed": args.seed, "rounds": args.rounds, "docs_per_round": args.docs_per_round,
        "pseudo_num": args.pseudo_num, "n_init_eval": args.n_init_eval, "n_preserve": args.n_preserve,
        "model_name": args.model_name, "gr_checkpoint": args.gr_checkpoint, "id_num": args.id_num,
        "mom2_update_weight": args.mom2_update_weight, "preserve_lambda": args.preserve_lambda,
        "z_batch_size": args.z_batch_size, "round_beams": args.round_beams, "final_beams": args.final_beams,
        "round_eval_batch": args.round_eval_batch, "final_eval_batch": args.final_eval_batch,
        "final_init_full": not args.final_init_subset, "layers": [], "smoke": args.smoke,
    }
    set_seed(args.seed)
    log(f"PREP {run_dir}")
    split: Dict[str, Any] = build_split(cfg, run_dir)
    cfg["split"] = split

    mt: ModelAndTokenizer = load_model(cfg)
    docids: Dict[int, List[str]] = load_docids()

    # ---- preserved-key statistic C0: computed ONCE, read by both methods ----
    hp: T5DocIDEditHyperParams = make_hparams(cfg, run_dir)
    editor: T5DocIDMOSE = T5DocIDMOSE(hp)
    layers: List[int] = edit_layers(editor, n_positions=len(next(iter(docids.values()))))
    cfg["layers"] = layers
    layer: int
    for layer in layers:
        t0: float = time.time()
        editor._get_mose_covariance(mt=mt, layer_idx=layer, cov_data_file=hp.covariance_data_file)
        log(f"C0 for layer {layer}: {time.time() - t0:.1f}s")

    # ---- no-edit baseline ----
    base: Dict[str, Any] = {"provenance": provenance(sys.argv)}
    init_round: List[Dict[str, Any]] = read_json(run_dir / "data" / "init_test_round.json")
    init_full: List[Dict[str, Any]] = read_json(run_dir / "data" / "init_test_full.json")
    new_all: List[Dict[str, Any]] = []
    r: int
    for r in range(cfg["rounds"]):
        new_all.extend(read_json(run_dir / "data" / f"round_{r + 1:02d}_test.json"))

    init_trie: Any = build_trie(mt, docids, list(range(N_INIT_DOCS)))
    full_trie: Any = build_trie(mt, docids, sorted(docids.keys()))
    t0 = time.time()
    base["init_round"] = evaluate(mt, init_trie, docids, init_round, cfg["round_beams"], cfg["round_eval_batch"])
    log(f"base C_init (per-round set, beams {cfg['round_beams']}): {base['init_round']}  [{time.time() - t0:.0f}s]")
    final_init: List[Dict[str, Any]] = init_full if cfg["final_init_full"] else init_round
    t0 = time.time()
    base["final_init"] = evaluate(mt, full_trie, docids, final_init, cfg["final_beams"], cfg["final_eval_batch"])
    log(f"base C_init (final set, beams {cfg['final_beams']}): {base['final_init']}  [{time.time() - t0:.0f}s]")
    t0 = time.time()
    base["final_new"] = evaluate(mt, full_trie, docids, new_all, cfg["final_beams"], cfg["final_eval_batch"])
    log(f"base C_new, no adaptation, full trie: {base['final_new']}  [{time.time() - t0:.0f}s]")

    write_json(run_dir / "base.json", base)
    cfg["provenance"] = provenance(sys.argv)
    write_json(run_dir / "config.json", cfg)
    log("PREP DONE")


def cmd_edit(args: argparse.Namespace) -> None:
    run_dir: Path = Path(args.run_dir)
    cfg: Dict[str, Any] = read_json(run_dir / "config.json")
    method: str = args.method
    out_dir: Path = run_dir / method
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    log(f"EDIT method={method} run={run_dir}")

    mt: ModelAndTokenizer = load_model(cfg)
    docids: Dict[int, List[str]] = load_docids()
    hp: T5DocIDEditHyperParams = make_hparams(cfg, run_dir)
    editor: T5DocIDDOME = T5DocIDMOSE(hp) if method == "mose" else T5DocIDDOME(hp)

    init_round: List[Dict[str, Any]] = read_json(run_dir / "data" / "init_test_round.json")
    slices: List[List[Dict[str, Any]]] = []
    active: List[int] = list(range(N_INIT_DOCS))
    results: Dict[str, Any] = {"method": method, "provenance": provenance(sys.argv), "rounds": []}

    r: int
    for r in range(cfg["rounds"]):
        rnd: Dict[str, Any] = cfg["split"]["rounds"][r]
        requests: List[Dict[str, Any]] = read_json(run_dir / "data" / f"round_{r + 1:02d}_edit.json")
        slices.append(read_json(run_dir / "data" / f"round_{r + 1:02d}_test.json"))
        targets: List[Dict[str, Any]] = expand_requests_to_targets(requests)
        log(f"[{method}] round {r + 1}/{cfg['rounds']}: {rnd['n_docs']} docs, {len(targets)} edit targets")

        torch.cuda.synchronize()
        t0: float = time.time()
        if method == "mose":
            editor.apply_mose_edit(mt=mt, edit_targets=targets, cov_data_file=hp.covariance_data_file,
                                   keep_original_weights=False)
        else:
            editor.apply_dome_edit(mt=mt, edit_targets=targets, keep_original_weights=False)
        torch.cuda.synchronize()
        edit_s: float = time.time() - t0

        active.extend(rnd["docs"])
        trie: Any = build_trie(mt, docids, active)
        t0 = time.time()
        ev: Dict[str, Any] = {"init": evaluate(mt, trie, docids, init_round, cfg["round_beams"], cfg["round_eval_batch"])}
        s: int
        for s in range(r + 1):
            ev[f"s{s + 1}"] = evaluate(mt, trie, docids, slices[s], cfg["round_beams"], cfg["round_eval_batch"])
        eval_s: float = time.time() - t0

        row: Dict[str, Any] = {
            "round": r + 1, "n_docs": rnd["n_docs"], "n_targets": len(targets),
            "edit_seconds": edit_s, "tpd": edit_s / max(1, rnd["n_docs"]), "eval_seconds": eval_s, "eval": ev,
        }
        results["rounds"].append(row)
        write_json(out_dir / "results.json", results)
        k10: str = "R@10"
        log(f"[{method}] round {r + 1} done: edit {edit_s:.0f}s (TPD {row['tpd']:.2f}s), eval {eval_s:.0f}s | "
            f"C_init R@10 {ev['init'].get(k10, 0):.4f} | newest slice R@10 {ev[f's{r + 1}'].get(k10, 0):.4f} | "
            f"slice1 R@10 {ev['s1'].get(k10, 0):.4f}")

    # ---- final, paper-style evaluation: full trie (== active after the last round) ----
    full_trie: Any = build_trie(mt, docids, active)
    final_init: List[Dict[str, Any]] = (read_json(run_dir / "data" / "init_test_full.json")
                                        if cfg["final_init_full"] else init_round)
    new_all: List[Dict[str, Any]] = [item for sl in slices for item in sl]
    t0 = time.time()
    results["final"] = {
        "init": evaluate(mt, full_trie, docids, final_init, cfg["final_beams"], cfg["final_eval_batch"]),
        "new": evaluate(mt, full_trie, docids, new_all, cfg["final_beams"], cfg["final_eval_batch"]),
    }
    log(f"[{method}] FINAL (beams {cfg['final_beams']}) C_init {results['final']['init']} | "
        f"C_new {results['final']['new']}  [{time.time() - t0:.0f}s]")
    write_json(out_dir / "results.json", results)
    if not cfg.get("smoke"):
        torch.save(mt.model.state_dict(), out_dir / "final_model.pt")
    log(f"EDIT DONE method={method}")


def main() -> None:
    p: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub: Any = p.add_subparsers(dest="cmd", required=True)

    pp: argparse.ArgumentParser = sub.add_parser("prep")
    pp.add_argument("--run_dir", required=True)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--rounds", type=int, default=10)
    pp.add_argument("--docs_per_round", type=int, default=0, help="0 = all (|C_new| / rounds)")
    pp.add_argument("--pseudo_num", type=int, default=10)
    pp.add_argument("--n_init_eval", type=int, default=1000, help="C_init queries evaluated after every round")
    pp.add_argument("--final_init_subset", action="store_true", help="final C_init eval on the per-round subset")
    pp.add_argument("--n_preserve", type=int, default=20000, help="train1 queries used to estimate C0")
    pp.add_argument("--model_name", default="../huggingface/t5-base")
    pp.add_argument("--gr_checkpoint", default="data/output/t5-base-rq-ckpts/34.pt")
    pp.add_argument("--id_num", type=int, default=128)
    pp.add_argument("--mom2_update_weight", type=float, default=100.0)
    pp.add_argument("--preserve_lambda", type=float, default=1.0)
    pp.add_argument("--z_batch_size", type=int, default=64)
    pp.add_argument("--round_beams", type=int, default=10)
    pp.add_argument("--final_beams", type=int, default=100)
    pp.add_argument("--round_eval_batch", type=int, default=64)
    pp.add_argument("--final_eval_batch", type=int, default=8)
    pp.add_argument("--smoke", action="store_true")

    pe: argparse.ArgumentParser = sub.add_parser("edit")
    pe.add_argument("--run_dir", required=True)
    pe.add_argument("--method", choices=["dome", "mose"], required=True)

    args: argparse.Namespace = p.parse_args()
    if args.cmd == "prep":
        cmd_prep(args)
    else:
        cmd_edit(args)


if __name__ == "__main__":
    main()
