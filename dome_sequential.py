"""Sequential (multi-round) editing with upstream DOME (GR/DOME, unmodified) on the t5-base GR model.

Each round edits a fresh batch of new docs into the model the previous round produced, using
upstream's own functions: build_requests -> compute_z -> apply_dome. Nothing is re-trained.

Design choices (flagged; each one is part of the experiment):
- Docs: one fixed random order (seed) of the pool, cut into consecutive batches; no doc twice.
  --sample_from dev2 = only new docs with NQ dev queries; all = every new doc.
- Covariance C0 of the preserved keys (train1 query->docid pairs): by default computed once on
  the ORIGINAL model and reused every round (what chaining upstream's run_dome.py with one
  --cache_dir does). --refresh_cov recomputes it on the current (already edited) model before
  every round after the first, same pairs, same sample size. Earlier rounds' edits are not
  added to the protected set in either mode.
- Per-round eval (--eval_beams, default 10): a fixed 1,000-query sample of dev1 (init) and the
  dev2 queries of every doc edited so far (held_new, tagged with the round that added the doc).
  After the last round: full dev1 and all held_new at --final_beams (100, upstream's setting).
- Edit retention: request accuracy (upstream's metric) on this round's requests and on a
  fixed-size sample of each earlier round's requests.

Writes the runlib layout (run.json, metrics.jsonl, items.jsonl, layers.jsonl, logs/main.log).
    ./exp tail <run>      or      ./exp show <run> -m R@10
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ME: str = os.path.dirname(os.path.abspath(__file__))
DOME_DIR: str = os.environ.get('DOME_DIR', os.path.join(ME, '..', 'DOME'))
sys.path.insert(0, ME)
sys.path.insert(0, DOME_DIR)
sys.path.insert(0, os.path.join(DOME_DIR, 'scripts'))
from runlib import Run  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from dome.compute_z import compute_z  # noqa: E402
from dome.covariance import compute_covariance, get_covariance  # noqa: E402
from dome.editor import apply_dome, build_requests, request_accuracy  # noqa: E402
from dome.hparams import DOMEHyperParams  # noqa: E402
from dome.nethook import get_module  # noqa: E402
from dome.utils import build_docid_trie, docid_to_str, load_docid_map, read_json, set_seed  # noqa: E402
from dome.nethook import collect_outputs  # noqa: E402
from locate_layers import make_samples, target_prob  # noqa: E402
from edit_vector_stats import dist  # noqa: E402
from mose_upstream import apply_mose  # noqa: E402


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


@torch.no_grad()
def evaluate(model: Any, tok: Any, trie: Any, docid_map: Dict[int, List[int]], queries: List[Dict[str, Any]],
             num_beams: int, batch_size: int) -> List[Dict[str, Any]]:
    """Constrained beam search (upstream's trie over all docids) + teacher-forced gold metrics.
    queries: {qid, query, docid, ...}. Returns one row per query with gold_rank etc."""
    dev: Any = next(model.parameters()).device
    eos: int = tok.eos_token_id
    pad: int = tok.pad_token_id
    rows: List[Dict[str, Any]] = []
    i: int
    for i in range(0, len(queries), batch_size):
        b: List[Dict[str, Any]] = queries[i:i + batch_size]
        enc: Any = tok([q['query'] for q in b], return_tensors='pt', padding=True, truncation=True,
                       max_length=32).to(dev)
        golds: List[List[int]] = [tok.encode(docid_to_str(docid_map[q['docid']])) for q in b]
        out: torch.Tensor = model.generate(**enc, max_length=16, num_beams=num_beams,
                                           num_return_sequences=num_beams, early_stopping=True,
                                           prefix_allowed_tokens_fn=lambda _, s: trie.get(s.tolist()))
        L: int = max(len(g) for g in golds)
        labels: torch.Tensor = torch.full((len(b), L), -100, dtype=torch.long)
        j: int
        g: List[int]
        for j, g in enumerate(golds):
            labels[j, :len(g)] = torch.tensor(g)
        logits: torch.Tensor = model(**enc, labels=labels.to(dev)).logits.float()
        logp: torch.Tensor = logits.log_softmax(-1)
        seqs: List[List[int]] = out.view(len(b), num_beams, -1).tolist()
        for j, q in enumerate(b):
            gold: Tuple[int, ...] = tuple(golds[j])
            rank: Optional[int] = None
            top1: Optional[Tuple[int, ...]] = None
            k: int
            s: List[int]
            for k, s in enumerate(seqs[j]):
                t: List[int] = [x for x in s[1:] if x != pad]
                if eos in t:
                    t = t[:t.index(eos) + 1]
                if k == 0:
                    top1 = tuple(t)
                if rank is None and tuple(t) == gold:
                    rank = k + 1
            n: int = len(gold)
            gt: torch.Tensor = torch.tensor(gold, device=dev)
            body: int = n - 1  # docid tokens without EOS
            rows.append({**{k2: v for k2, v in q.items() if k2 != 'query'}, 'gold_rank': rank,
                         'top1': tok.decode(list(top1 or ()), skip_special_tokens=False),
                         'gold_tok_acc': (logits[j, :body].argmax(-1) == gt[:body]).float().mean().item(),
                         'gold_logprob': logp[j, torch.arange(n, device=dev), gt].sum().item()})
    return rows


def agg(rows: List[Dict[str, Any]], beams: int) -> Dict[str, float]:
    r: List[Optional[int]] = [x['gold_rank'] for x in rows]
    out: Dict[str, float] = {'n': len(rows),
                             'R@1': mean([float(x == 1) for x in r]),
                             'R@10': mean([float(x is not None and x <= 10) for x in r]),
                             f'MRR@{beams}': mean([1.0 / x if x else 0.0 for x in r]),
                             'tok_acc': mean([x['gold_tok_acc'] for x in rows])}
    if beams >= 100:
        out['R@100'] = mean([float(x is not None and x <= 100) for x in r])
    ab: List[float] = [x['agree_base'] for x in rows if 'agree_base' in x]
    if ab:
        out['agree_base'] = mean(ab)
    return out


def locate_layers(model: Any, tok: Any, samples: List[Dict[str, Any]], module_tmp: str, window: int,
                  batch_size: int = 64, max_len: int = 32) -> Tuple[List[int], List[float]]:
    """Upstream stage (a), average patching (DOME/scripts/locate_layers.py, same functions and selection rule),
    run on the CURRENT model: best window of consecutive decoder layers by summed gold-token prob drop."""
    base: torch.Tensor = target_prob(model, tok, samples, max_len, batch_size)
    n_layers: int = model.config.num_decoder_layers
    names: List[str] = [module_tmp.format(l) for l in range(n_layers)]
    means: Dict[str, torch.Tensor] = collect_outputs(model, tok, [x['text'] for x in samples],
                                                     [x['prefix'] for x in samples], names, max_len, batch_size)
    effects: List[float] = []
    name: str
    for name in names:
        patched: torch.Tensor = target_prob(model, tok, samples, max_len, batch_size,
                                            patch=(get_module(model, name), means[name].mean(0)))
        effects.append((base - patched).mean().item())
    scores: List[float] = [sum(effects[i:i + window]) for i in range(n_layers - window + 1)]
    start: int = max(range(len(scores)), key=lambda i: scores[i])
    return list(range(start, start + window)), effects


def fmt_t(s: float) -> str:
    s = int(max(0, s))
    return f'{s // 3600}h{(s % 3600) // 60:02d}m'


def main() -> None:
    p: argparse.ArgumentParser = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--rounds', type=int, required=True)
    p.add_argument('--docs_per_round', type=int, required=True)
    p.add_argument('--sample_from', choices=['dev2', 'all'], default='all')
    p.add_argument('--data_dir', default=os.path.join(DOME_DIR, 'data', 'nq320k'))
    p.add_argument('--model_path', default=os.path.join(ME, 'data/output/t5-base-rq-ckpts/hf_34'))
    p.add_argument('--hparams', default=os.path.join(ME, 'runs/dome_upstream_t5base_common/hp_L0-4.json'))
    p.add_argument('--cache_dir', default=os.path.join(ME, 'runs/dome_upstream_t5base_common/stats'))
    p.add_argument('--pseudo_num', type=int, default=10)
    p.add_argument('--eval_beams', type=int, default=10)
    p.add_argument('--final_beams', type=int, default=100)
    p.add_argument('--init_sample', type=int, default=1000, help='dev1 queries scored every round')
    p.add_argument('--retention_sample', type=int, default=1000, help='requests per earlier round re-checked')
    p.add_argument('--save_final', action='store_true')
    p.add_argument('--relocate_layers', action='store_true',
                   help='before every round, rerun upstream layer search (average patching) on the current model '
                        'and edit the window it picks')
    p.add_argument('--layer_starts', type=int, nargs='*', default=None,
                   help='fixed block schedule: round r edits the window starting at layer_starts[(r-1) %% len] '
                        '(window size = len(hparams layers)); cycles when there are fewer starts than rounds')
    p.add_argument('--locate_queries', default='train1.json')
    p.add_argument('--locate_num', type=int, default=500, help='queries for the layer search (upstream default)')
    p.add_argument('--save_round_weights', action='store_true',
                   help='after every round, save every FFN wo weight edited so far (to re-evaluate rounds later)')
    p.add_argument('--refresh_cov', action='store_true',
                   help='recompute C0 on the current edited model before every round after the first')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mose_post', choices=['none', 'scale', 'translate'], default='none',
                   help='MOSE only: step after the rotation (mose_upstream.py): per-dimension scale or additive translate')
    p.add_argument('--update', choices=['dome', 'mose'], default='dome',
                   help="stage (c): upstream DOME's additive update, or MOSE's rotation (mose_upstream.py)")
    p.add_argument('--preserve_lambda', type=float, default=1.0,
                   help='MOSE only: weight of the preserved keys = preserve_lambda * mom2_update_weight')
    p.add_argument('--no_eval', action='store_true',
                   help='replay: skip all retrieval scoring (round 0, per round, final); still records edit vectors, '
                        'weight update sizes and request accuracy')
    p.add_argument('--dome_sha', default=os.environ.get('DOME_SHA', ''),
                   help='DOME commit when DOME_DIR is a git-archive export (no .git)')
    p.add_argument('--log_update', action='store_true', help="print stage (c)'s own per-layer log (verbose=True)")
    p.add_argument('--resume_from', default=None,
                   help='continue a finished run: load its round_weights/round<R>.pt and edit rounds R+1 .. --rounds '
                        '(same seed, docs per round, hparams and schedule; checked)')
    p.add_argument('--then_all', action='store_true',
                   help='with --sample_from dev2: after the first --resume_round rounds of the dev2 order, continue with '
                        'all other new docs (remaining dev2 docs and docs without dev2 queries, shuffled together)')
    p.add_argument('--save_every', type=int, default=1, help='with --save_round_weights: only every N rounds (+ last)')
    p.add_argument('--stop_init_r1', type=float, default=-1.0,
                   help='stop when old-doc R@1 (per-round sample) falls below this; a singular solve also stops the run')
    p.add_argument('--compare_layers', default=None,
                   help="replay check: a finished run's layers.jsonl; logs this run's update norms against it")
    args: argparse.Namespace = p.parse_args()

    set_seed(args.seed)
    run: Run = Run.start(args.run_dir, kind='dome_sequential', argv=sys.argv, config=vars(args),
                         question=f'Upstream DOME, {args.rounds} sequential rounds x {args.docs_per_round} new docs '
                                  f'(t5-base, NQ320k): does it keep earlier rounds and old docs?',
                         logs=['logs/main.log'])
    log: Callable[..., None] = lambda *a: print(time.strftime('[%H:%M:%S]'), *a, flush=True)  # noqa: E731
    log(f'DOME git: {args.dome_sha or os.popen(f"git -C {DOME_DIR} rev-parse HEAD").read().strip()} ({DOME_DIR})')

    hp: DOMEHyperParams = DOMEHyperParams.from_json(args.hparams)
    tok: Any = AutoTokenizer.from_pretrained(args.model_path)
    model: Any = AutoModelForSeq2SeqLM.from_pretrained(args.model_path).cuda().eval()
    d: str = args.data_dir
    docid_map: Dict[int, List[int]] = load_docid_map([os.path.join(d, 'corpus_docids_rq_1.json'),
                                                      os.path.join(d, 'corpus_docids_rq_2.json')])
    trie: Any = build_docid_trie(tok, docid_map, model.config.decoder_start_token_id)
    n_old: int = len(read_json(os.path.join(d, 'corpus1.json')))
    new_docs: List[str] = read_json(os.path.join(d, 'corpus2.json'))
    dev1: List[List[Any]] = read_json(os.path.join(d, 'dev1.json'))
    dev2: List[List[Any]] = read_json(os.path.join(d, 'dev2.json'))
    pseudo: Dict[int, List[str]] = defaultdict(list)
    q: str
    idx: int
    for q, idx in read_json(os.path.join(d, 'train2.json.qg.json')):
        pseudo[int(idx)].append(q)

    # fixed doc order, consecutive batches
    pool: List[int] = sorted({int(x[1]) for x in dev2}) if args.sample_from == 'dev2' else \
        list(range(n_old, n_old + len(new_docs)))
    random.Random(args.seed).shuffle(pool)
    src_cfg: Dict[str, Any] = {}
    start_r: int = 1
    if args.resume_from:
        with open(os.path.join(args.resume_from, 'run.json')) as f:
            src_cfg = json.load(f)['config']
        k0: str
        for k0 in ('seed', 'docs_per_round', 'sample_from', 'layer_starts', 'refresh_cov', 'update', 'data_dir',
                   'model_path', 'pseudo_num'):
            assert src_cfg.get(k0) == getattr(args, k0), f'--resume_from: {k0} differs ({src_cfg.get(k0)} vs {getattr(args, k0)})'
        with open(src_cfg['hparams']) as f:
            assert json.load(f) == json.load(open(args.hparams)), '--resume_from: hparams differ'
        start_r = int(src_cfg['rounds']) + 1
    if args.then_all:
        assert args.sample_from == 'dev2'
        head: List[int] = pool[:(start_r - 1) * args.docs_per_round]
        used: set = set(head)
        rest: List[int] = [g for g in range(n_old, n_old + len(new_docs)) if g not in used]
        random.Random(args.seed + 7).shuffle(rest)
        pool = head + rest
    need: int = args.rounds * args.docs_per_round
    assert need <= len(pool), f'{need} docs needed, pool has {len(pool)}'
    batches: List[List[int]] = [sorted(pool[r * args.docs_per_round:(r + 1) * args.docs_per_round])
                                for r in range(args.rounds)]
    round_of: Dict[int, int] = {g: r + 1 for r, b in enumerate(batches) for g in b}
    held_new_all: List[Dict[str, Any]] = [{'qid': f'dev2_{i}', 'query': x[0], 'docid': int(x[1]),
                                           'split': 'held_new', 'doc_round': round_of[int(x[1])]}
                                          for i, x in enumerate(dev2) if int(x[1]) in round_of]
    init_full: List[Dict[str, Any]] = [{'qid': f'dev1_{i}', 'query': x[0], 'docid': int(x[1]), 'split': 'init'}
                                       for i, x in enumerate(dev1)]
    init_s: List[Dict[str, Any]] = random.Random(args.seed + 1).sample(init_full, min(args.init_sample, len(init_full)))
    log(f'{args.rounds} rounds x {args.docs_per_round} docs ({args.sample_from} pool of {len(pool)}); '
        f'held_new queries over all rounds: {len(held_new_all)}; init sample {len(init_s)}')
    eb: int = args.eval_beams
    ebs: int = 32 if eb <= 10 else 4
    axes: Dict[str, Any] = {'method': 'dome_additive' if args.update == 'dome' else 'mose_rotation', 'layers': hp.layers, 'batch_size': args.docs_per_round,
                            'lambda': hp.mom2_update_weight, 'seed': args.seed, 'selector': 'patching',
                            'cov': 'refresh' if args.refresh_cov else 'original',
                            'relocate': bool(args.relocate_layers), 'layer_starts': args.layer_starts}
    if args.update == 'mose':
        axes['preserve_lambda'] = args.preserve_lambda
        axes['mose_post'] = args.mose_post
    if hasattr(hp, 'update_scale'):  # DOME e8e8481 and later
        axes['update_scale'] = hp.update_scale
    ref_norms: Dict[Tuple[int, str], float] = {}
    if args.compare_layers:
        with open(args.compare_layers) as f:
            for line in f:
                x: Dict[str, Any] = json.loads(line)
                ref_norms[(int(x['round']), x['module'])] = float(x['update_norm'])
    assert not (args.relocate_layers and args.layer_starts), 'use --relocate_layers or --layer_starts, not both'
    loc_samples: List[Dict[str, Any]] = []
    if args.relocate_layers:
        loc_pairs: List[List[Any]] = read_json(os.path.join(d, args.locate_queries))
        loc_pairs = random.Random(args.seed).sample(loc_pairs, min(args.locate_num, len(loc_pairs)))
        loc_samples = make_samples(tok, loc_pairs, docid_map)
    window: int = len(hp.layers)
    edited_ever: List[str] = []

    # covariance of preserved knowledge: once, on the original model
    run.phase('covariance', note='C0 on the original model (cached)')
    wo_names: List[str] = [hp.module_tmp.format(l) + '.wo' for l in hp.layers]
    cov_pairs: List[List[Any]] = read_json(os.path.join(d, 'train1.json'))
    random.Random(args.seed).shuffle(cov_pairs)
    tc0: float = time.time()
    cov: Dict[str, torch.Tensor] = get_covariance(model, tok, cov_pairs, docid_map, wo_names, hp, args.cache_dir)
    t_cov0: float = time.time() - tc0
    log(f'covariance for {len(wo_names)} layers ready in {t_cov0:.0f}s (0 = cached)')
    run.metric(**axes, config='round000', round=0, split='cost', metric='cov0_seconds', value=t_cov0,
               n=hp.mom2_n_samples, beams=args.eval_beams)

    # round 0: unedited model
    base_top1: Dict[str, str] = {}
    if not args.no_eval:
        run.phase('eval', note='round 0 (no edit)')
        base_rows: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, init_s, eb, ebs)
        base_top1 = {r['qid']: r['top1'] for r in base_rows}
        base_new: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, held_new_all, eb, ebs)
        for split, rows in (('init', base_rows), ('held_new', base_new)):
            for k, v in agg(rows, eb).items():
                run.metric(**axes, config='round000', round=0, split=split, metric=k, value=v, n=len(rows), beams=eb)
            run.items([{**r, **axes, 'round': 0, 'beams': eb} for r in rows])
        log(f'round 0: init {agg(base_rows, eb)}  held_new(all rounds) {agg(base_new, eb)}')

    if args.resume_from:  # after round 0 (base_top1 is from the unedited model)
        src_w: Dict[str, torch.Tensor] = torch.load(os.path.join(args.resume_from, 'round_weights',
                                                                f'round{start_r - 1:03d}.pt'))
        nm: str
        with torch.no_grad():
            for nm in src_w:
                get_module(model, nm).weight.copy_(src_w[nm].to(get_module(model, nm).weight.device))
        edited_ever += [nm for nm in src_w if nm not in edited_ever]
        log(f'resumed from {args.resume_from} after round {start_r - 1}: {len(src_w)} edited wo weights loaded')
        hp.layers = []  # force the schedule to set layers (and covariance) in the first resumed round
        del src_w
    all_reqs: Dict[int, List[Dict[str, Any]]] = {}  # round -> retention sample of its requests
    t_start: float = time.time()
    last_r: int = start_r - 1
    broke: str = ''
    r: int
    for r in range(start_r, args.rounds + 1):
        t0: float = time.time()
        docs: List[int] = batches[r - 1]
        items: List[Tuple[str, int]] = []
        g: int
        for g in docs:
            items.append((new_docs[g - n_old], g))
            items += [(x, g) for x in pseudo[g][:args.pseudo_num]]
        done_frac: float = (r - start_r) / (args.rounds - start_r + 1)
        eta: str = fmt_t((time.time() - t_start) / done_frac * (1 - done_frac)) if r > start_r else '?'
        run.phase('edit', done=r - 1, total=args.rounds, note=f'round {r}: edit vectors · ETA {eta}')
        t_loc: float = 0.0
        new_layers: List[int] = hp.layers
        if args.relocate_layers:
            run.phase('locate', done=r - 1, total=args.rounds, note=f'round {r}: layer search · ETA {eta}')
            tl: float = time.time()
            effects: List[float]
            new_layers, effects = locate_layers(model, tok, loc_samples, hp.module_tmp, window)
            t_loc = time.time() - tl
            log(f'round {r}: layer search {t_loc:.0f}s -> layers {new_layers} (was {hp.layers}); '
                f'prob drop per layer {[round(e, 4) for e in effects]}')
            run.metric(**axes, config=f'round{r:03d}', round=r, split='cost', metric='locate_seconds', value=t_loc,
                       n=len(loc_samples), beams=eb)
        if args.layer_starts:
            st: int = args.layer_starts[(r - 1) % len(args.layer_starts)]
            new_layers = list(range(st, st + window))
            log(f'round {r}: scheduled layers {new_layers} (was {hp.layers})')
        if args.relocate_layers or args.layer_starts:
            if new_layers != hp.layers or r == start_r:
                hp.layers = new_layers
                axes['layers'] = new_layers
                wo_names = [hp.module_tmp.format(l) + '.wo' for l in hp.layers]
                if not (args.refresh_cov and r > 1):  # C0 of the original model (cached per layer)
                    cov = get_covariance(model if r == 1 else None, tok, cov_pairs, docid_map, wo_names, hp,
                                         args.cache_dir)
        edited_ever += [n for n in wo_names if n not in edited_ever]
        t_cov: float = 0.0
        if args.refresh_cov and r > 1:
            run.phase('covariance', done=r - 1, total=args.rounds, note=f'round {r}: C0 on edited model · ETA {eta}')
            tc: float = time.time()
            cov = compute_covariance(model, tok, cov_pairs, docid_map, wo_names, hp.mom2_n_samples,
                                     hp.mom2_batch_size)
            t_cov = time.time() - tc
            run.phase('edit', done=r - 1, total=args.rounds, note=f'round {r}: edit vectors · ETA {eta}')
        reqs: List[Dict[str, Any]]
        n_ok: int
        reqs, n_ok = build_requests(model, tok, items, docid_map)
        random.Random(args.seed + r).shuffle(reqs)
        zs: torch.Tensor
        ok: torch.Tensor
        zs, ok = compute_z(model, tok, reqs, hp, verbose=False)
        t_z: float = time.time() - t0 - t_cov - t_loc
        # edit vectors: delta = z - h at the output of the block's last FFN (same quantity as edit_vector_stats.py)
        tv: float = time.time()
        out_name: str = hp.module_tmp.format(hp.layers[-1])
        r_texts: List[str] = [x['text'] for x in reqs]
        r_prefixes: List[List[int]] = [x['prefix'] for x in reqs]
        h_pre: torch.Tensor = collect_outputs(model, tok, r_texts, r_prefixes, [out_name], 32, 64)[out_name].float().cpu()
        delta: torch.Tensor = zs.float().cpu() - h_pre
        t_vec: float = time.time() - tv
        before: Dict[str, torch.Tensor] = {n: get_module(model, n).weight.detach().clone() for n in wo_names}
        run.phase('edit', done=r - 1, total=args.rounds, note=f'round {r}: weight update · ETA {eta}')
        mose_info: List[Dict[str, float]] = []
        if args.update == 'mose':
            mose_info = apply_mose(model, tok, reqs, zs, cov, hp, preserve_lambda=args.preserve_lambda, verbose=True,
                                   post=args.mose_post)
        else:
            try:
                apply_dome(model, tok, reqs, zs, cov, hp, verbose=args.log_update)
            except torch._C._LinAlgError as e:  # singular system: the run has broken; restore this round's weights
                with torch.no_grad():
                    for n in wo_names:
                        get_module(model, n).weight.copy_(before[n])
                broke = f'round {r}: {e}'
                log(f'BROKE in round {r} (weight update failed: {e}); weights restored to round {r - 1}')
                run.headline(f'broke in round {r}: singular weight update')
                break
        t_edit: float = time.time() - t0 - t_cov - t_loc - t_vec
        h_post: torch.Tensor = collect_outputs(model, tok, r_texts, r_prefixes, [out_name], 32, 64)[out_name].float().cpu()
        moved: torch.Tensor = h_post - h_pre
        d_norm: torch.Tensor = delta.norm(dim=-1)
        ev: Dict[str, Any] = {'delta_norm': dist(d_norm), 'h_norm': dist(h_pre.norm(dim=-1)),
                              'delta_over_h': dist(d_norm / h_pre.norm(dim=-1)), 'moved_norm': dist(moved.norm(dim=-1)),
                              'realised': dist((moved * delta).sum(-1) / d_norm.pow(2)),
                              'cosine_moved_delta': dist(torch.cosine_similarity(moved, delta, dim=-1)),
                              'reached_target': ok.float().mean().item()}
        ev_dir: str = os.path.join(args.run_dir, 'edit_vectors')
        os.makedirs(ev_dir, exist_ok=True)
        torch.save({'layers': hp.layers, 'delta_norm': d_norm, 'h_norm': h_pre.norm(dim=-1),
                    'moved_norm': moved.norm(dim=-1), 'realised': (moved * delta).sum(-1) / d_norm.pow(2),
                    'reached_target': ok.cpu()}, os.path.join(ev_dir, f'round{r:03d}.pt'))
        with open(os.path.join(ev_dir, f'round{r:03d}.json'), 'w') as f:
            json.dump({'round': r, 'layers': hp.layers, 'n_requests': len(reqs), **ev}, f, indent=2)
        log(f'round {r}: edit vectors |delta| mean {ev["delta_norm"]["mean"]:.0f} median {ev["delta_norm"]["p50"]:.0f} '
            f'| |delta|/|h| {ev["delta_over_h"]["mean"]:.2f} | realised {ev["realised"]["mean"]:.3f} '
            f'| reached target {ev["reached_target"]:.3f}')
        del h_pre, h_post, moved, delta
        layer_rows: List[Dict[str, Any]] = [
            {**axes, 'round': r, 'layer': int(n.split('.')[2]), 'module': n,
             'rel_weight_change': ((get_module(model, n).weight - before[n]).norm() / before[n].norm()).item(),
             'update_norm': (get_module(model, n).weight - before[n]).norm().item()} for n in wo_names]
        mi: Dict[str, float]
        for mi in mose_info:
            next(x for x in layer_rows if x['layer'] == int(mi['layer'])).update(
                {f'mose_{k}': v for k, v in mi.items() if k != 'layer'})
        run.layers(layer_rows)
        if ref_norms:
            diffs: List[str] = []
            x2: Dict[str, Any]
            for x2 in layer_rows:
                ref: Optional[float] = ref_norms.get((r, x2['module']))
                diffs.append(f"{x2['layer']}: {x2['update_norm']:.1f} vs {ref if ref is None else round(ref, 1)}")
            rel: List[float] = [abs(x2['update_norm'] / ref_norms[(r, x2['module'])] - 1) for x2 in layer_rows
                                if (r, x2['module']) in ref_norms]
            log(f'round {r}: REPLAY CHECK update norm (this vs source) {"; ".join(diffs)} | '
                f'max rel diff {max(rel) if rel else float("nan"):.2e}')
            run.metric(**axes, config=f'round{r:03d}', round=r, beams=eb, split='replay_check',
                       metric='max_rel_update_norm_diff', value=max(rel) if rel else float('nan'), n=len(rel))
            if r == 1 and (not rel or max(rel) > 0.01):
                raise SystemExit('REPLAY CHECK FAILED: round 1 does not reproduce the source run (>1% update norm)')
        del before
        acc_now: float = request_accuracy(model, tok, reqs)
        all_reqs[r] = random.Random(args.seed).sample(reqs, min(args.retention_sample, len(reqs)))
        ret: Dict[int, float] = {s: request_accuracy(model, tok, all_reqs[s]) for s in sorted(all_reqs) if s < r}

        cfg: str = f'round{r:03d}'
        base_m: Dict[str, Any] = {**axes, 'config': cfg, 'round': r, 'beams': eb}
        if args.no_eval:
            run.metric(**base_m, split='edit', metric='request_acc', value=acc_now, n=len(reqs))
            for s, v in ret.items():
                run.metric(**base_m, split=f'edit_b{s:03d}', metric='request_acc', value=v, n=len(all_reqs[s]))
            for k in ('delta_norm', 'delta_over_h', 'realised', 'cosine_moved_delta', 'moved_norm', 'h_norm'):
                run.metric(**base_m, split='edit_vector', metric=f'{k}_mean', value=ev[k]['mean'], n=len(reqs))
                run.metric(**base_m, split='edit_vector', metric=f'{k}_p50', value=ev[k]['p50'], n=len(reqs))
            run.metric(**base_m, split='edit_vector', metric='reached_target', value=ev['reached_target'], n=len(reqs))
            log(f'ROUND {r}/{args.rounds} (no eval): layers {hp.layers}, {len(reqs)} requests, '
                f'round total {time.time() - t0:.0f}s | req acc now {acc_now:.3f}, earlier rounds '
                f'{mean(list(ret.values())) if ret else float("nan"):.3f}')
            run.headline(f'round {r}/{args.rounds} (replay, no eval): |delta| {ev["delta_norm"]["mean"]:.0f}, '
                         f'realised {ev["realised"]["mean"]:.3f}')
            if args.save_round_weights:
                wdir0: str = os.path.join(args.run_dir, 'round_weights')
                os.makedirs(wdir0, exist_ok=True)
                torch.save({n: get_module(model, n).weight.detach().cpu() for n in edited_ever},
                           os.path.join(wdir0, f'round{r:03d}.pt'))
            continue
        run.phase('eval', done=r - 1, total=args.rounds, note=f'round {r}: eval · ETA {eta}')
        init_rows: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, init_s, eb, ebs)
        for x in init_rows:
            x['agree_base'] = float(x['top1'] == base_top1[x['qid']])
        so_far: List[Dict[str, Any]] = [x for x in held_new_all if x['doc_round'] <= r]
        new_rows: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, so_far, eb, ebs)
        for k, v in agg(init_rows, eb).items():
            run.metric(**base_m, split='init', metric=k, value=v, n=len(init_rows))
        for k, v in agg(new_rows, eb).items():
            run.metric(**base_m, split='held_new', metric=k, value=v, n=len(new_rows))
        per_batch: Dict[int, Dict[str, float]] = {}
        s: int
        for s in range(1, r + 1):
            rows_s: List[Dict[str, Any]] = [x for x in new_rows if x['doc_round'] == s]
            if rows_s:
                per_batch[s] = agg(rows_s, eb)
                run.metric(**base_m, split=f'held_new_b{s:03d}', metric='R@10', value=per_batch[s]['R@10'],
                           n=len(rows_s))
                run.metric(**base_m, split=f'held_new_b{s:03d}', metric='R@1', value=per_batch[s]['R@1'],
                           n=len(rows_s))
        run.metric(**base_m, split='edit', metric='request_acc', value=acc_now, n=len(reqs))
        for s, v in ret.items():
            run.metric(**base_m, split=f'edit_b{s:03d}', metric='request_acc', value=v, n=len(all_reqs[s]))
        run.metric(**base_m, split='cost', metric='edit_seconds', value=t_edit, n=len(reqs))
        run.metric(**base_m, split='cost', metric='z_seconds', value=t_z, n=len(reqs))
        run.metric(**base_m, split='cost', metric='cov_seconds', value=t_cov, n=hp.mom2_n_samples)
        run.metric(**base_m, split='cost', metric='edit_vector_seconds', value=t_vec, n=len(reqs))
        for k in ('delta_norm', 'delta_over_h', 'realised', 'cosine_moved_delta', 'moved_norm', 'h_norm'):
            run.metric(**base_m, split='edit_vector', metric=f'{k}_mean', value=ev[k]['mean'], n=len(reqs))
            run.metric(**base_m, split='edit_vector', metric=f'{k}_p50', value=ev[k]['p50'], n=len(reqs))
        run.metric(**base_m, split='edit_vector', metric='reached_target', value=ev['reached_target'], n=len(reqs))
        if args.save_round_weights and (r % args.save_every == 0 or r == args.rounds):
            wdir: str = os.path.join(args.run_dir, 'round_weights')
            os.makedirs(wdir, exist_ok=True)
            torch.save({n: get_module(model, n).weight.detach().cpu() for n in edited_ever},
                       os.path.join(wdir, f'round{r:03d}.pt'))
        run.items([{**x, **axes, 'round': r, 'beams': eb} for x in init_rows + new_rows])

        a_i: Dict[str, float] = agg(init_rows, eb)
        a_n: Dict[str, float] = agg(new_rows, eb)
        newest: Dict[str, float] = per_batch.get(r, {'R@10': float('nan'), 'n': 0})
        log(f'ROUND {r}/{args.rounds}: layers {hp.layers}, {len(reqs)} requests, locate {t_loc:.0f}s, cov {t_cov:.0f}s, edit {t_edit:.0f}s, round total {time.time() - t0:.0f}s | '
            f'req acc now {acc_now:.3f}, earlier rounds {mean(list(ret.values())) if ret else float("nan"):.3f} | '
            f'init R@1 {a_i["R@1"]:.3f} R@10 {a_i["R@10"]:.3f} agree_base {a_i.get("agree_base", 0):.3f} | '
            f'held_new so far R@1 {a_n["R@1"]:.3f} R@10 {a_n["R@10"]:.3f} (n={len(new_rows)}) | '
            f'newest batch R@10 {newest["R@10"]:.3f} (n={newest["n"]})')
        run.headline(f'round {r}/{args.rounds}: init R@10 {a_i["R@10"]:.3f}, held_new R@10 {a_n["R@10"]:.3f}')
        last_r = r
        if args.stop_init_r1 >= 0 and a_i['R@1'] < args.stop_init_r1:
            broke = f'round {r}: old-doc R@1 {a_i["R@1"]:.3f} < {args.stop_init_r1}'
            log(f'BROKE after round {r}: old-doc R@1 {a_i["R@1"]:.3f} below {args.stop_init_r1}; stopping')
            break
    if broke and args.save_round_weights and last_r >= start_r:
        wdir2: str = os.path.join(args.run_dir, 'round_weights')
        os.makedirs(wdir2, exist_ok=True)
        torch.save({n: get_module(model, n).weight.detach().cpu() for n in edited_ever},
                   os.path.join(wdir2, f'round{last_r:03d}.pt'))

    if args.no_eval:
        run.headline(f'replay done ({args.rounds} rounds, no eval)')
        run.finish()
        log('finished (no eval)')
        return
    # final: full test sets at upstream's beam width
    fb: int = args.final_beams
    run.phase('final_eval', note=f'full dev1 + all held_new, {fb} beams')
    init_f: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, init_full, fb, 4)
    if broke:
        log(f'stopped: {broke}; final eval after round {last_r}')
    new_f: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map,
                                           [x for x in held_new_all if x['doc_round'] <= last_r], fb, 4)
    for split, rows in (('init_full', init_f), ('held_new_full', new_f)):
        for k, v in agg(rows, fb).items():
            run.metric(**axes, config='final', round=last_r, split=split, metric=k, value=v, n=len(rows),
                       beams=fb)
        run.items([{**x, **axes, 'round': 'final', 'beams': fb} for x in rows])
    a_i, a_n = agg(init_f, fb), agg(new_f, fb)
    log(f'FINAL ({fb} beams): dev1 (init, n={len(init_f)}) {a_i} | dev2 edited docs (held_new, n={len(new_f)}) {a_n}')
    run.headline(f'final: dev1 R@1 {a_i["R@1"]:.3f} R@10 {a_i["R@10"]:.3f} | new docs R@1 {a_n["R@1"]:.3f} '
                 f'R@10 {a_n["R@10"]:.3f} (n={len(new_f)})')
    if args.save_final:
        model.save_pretrained(os.path.join(args.run_dir, 'model_final'))
        tok.save_pretrained(os.path.join(args.run_dir, 'model_final'))
    run.finish()
    log('finished')


if __name__ == '__main__':
    main()
