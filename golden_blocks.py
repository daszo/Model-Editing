"""Brute-force golden-block search for upstream DOME (Golden Layers paper, sec. 4.1-4.2, but for DOME's
5-layer blocks): edit the SAME 100 proxy docs into the ORIGINAL model at every window of consecutive decoder
layers, score each window, restore the original weights, next window.

Paper analogue of each metric:
  request_acc  (edit requests correct after the edit)              ~ Rewrite Accuracy (what the paper ranks by)
  new R@1/R@10 (dev2 queries of the edited docs, never edited)      ~ Rephrase Accuracy (generalisation)
  old R@1/R@10, agree_base (fixed sample of dev1 queries)            ~ Locality (old docs kept)
Proxy docs = positions [proxy_start, proxy_start + n_docs) of the same seed-0 shuffle of the dev2 pool that
dome_sequential.py uses; with the defaults they are NOT among the 1,000 docs of the 10 x 100 runs, so blocks
picked here are chosen on held-out docs (the paper's proxy split).
Covariance C0 per layer: original model, cached in --cache_dir (computed once for missing layers).

    .venv/bin/python golden_blocks.py --run_dir runs/golden_blocks_t5large_100docs
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Tuple

import torch

from dome_sequential import (DOME_DIR, ME, DOMEHyperParams, agg, apply_dome, build_docid_trie, build_requests,
                             compute_z, evaluate, get_covariance, get_module, load_docid_map, read_json,
                             request_accuracy, set_seed)
from dome.nethook import collect_outputs
from edit_vector_stats import dist
from runlib import Run
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main() -> None:
    p: argparse.ArgumentParser = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--model_path', default=os.path.join(ME, 'data/output/t5-large-release'))
    p.add_argument('--data_dir', default=os.path.join(ME, 'data/nq320k_release'))
    p.add_argument('--hparams', default=os.path.join(ME, 'runs/dome_upstream_t5large_common/hp_L14-18.json'))
    p.add_argument('--cache_dir', default=os.path.join(ME, 'runs/dome_upstream_t5large_common/stats'))
    p.add_argument('--n_docs', type=int, default=100)
    p.add_argument('--proxy_start', type=int, default=1000, help='first position in the shuffled dev2 pool')
    p.add_argument('--window', type=int, default=5)
    p.add_argument('--starts', type=int, nargs='*', default=None, help='first layer of each window (default: all)')
    p.add_argument('--pseudo_num', type=int, default=10)
    p.add_argument('--new_beams', type=int, default=100)
    p.add_argument('--old_beams', type=int, default=10)
    p.add_argument('--old_sample', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    args: argparse.Namespace = p.parse_args()

    set_seed(args.seed)
    run: Run = Run.start(args.run_dir, kind='golden_blocks', argv=sys.argv, config=vars(args),
                         question=f'Which {args.window}-layer blocks are golden for DOME on this model: one edit of '
                                  f'{args.n_docs} proxy docs per block, from the original model',
                         logs=['logs/main.log'])
    log: Callable[..., None] = lambda *a: print(time.strftime('[%H:%M:%S]'), *a, flush=True)  # noqa: E731
    log(f'DOME git: {os.popen(f"git -C {DOME_DIR} rev-parse HEAD").read().strip()}')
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

    # same pool and shuffle as dome_sequential.py --sample_from dev2 --seed 0
    pool: List[int] = sorted({int(x[1]) for x in dev2})
    random.Random(args.seed).shuffle(pool)
    docs: List[int] = sorted(pool[args.proxy_start:args.proxy_start + args.n_docs])
    assert len(docs) == args.n_docs, f'pool has {len(pool)} docs'
    doc_set: set = set(docs)
    new_q: List[Dict[str, Any]] = [{'qid': f'dev2_{i}', 'query': x[0], 'docid': int(x[1]), 'split': 'proxy_new'}
                                   for i, x in enumerate(dev2) if int(x[1]) in doc_set]
    old_full: List[Dict[str, Any]] = [{'qid': f'dev1_{i}', 'query': x[0], 'docid': int(x[1]), 'split': 'old'}
                                      for i, x in enumerate(dev1)]
    old_q: List[Dict[str, Any]] = random.Random(args.seed + 1).sample(old_full, min(args.old_sample, len(old_full)))
    items: List[Tuple[str, int]] = []
    g: int
    for g in docs:
        items.append((new_docs[g - n_old], g))
        items += [(x, g) for x in pseudo[g][:args.pseudo_num]]

    n_layers: int = model.config.num_decoder_layers
    starts: List[int] = args.starts if args.starts else list(range(n_layers - args.window + 1))
    windows: List[List[int]] = [list(range(s, s + args.window)) for s in starts]
    all_wo: List[str] = sorted({hp.module_tmp.format(l) + '.wo' for w in windows for l in w})
    log(f'{args.n_docs} proxy docs (pool positions {args.proxy_start}-{args.proxy_start + args.n_docs - 1}), '
        f'{len(new_q)} of their dev2 queries, {len(old_q)} old-doc queries; {len(windows)} windows: '
        f'{windows[0]} ... {windows[-1]}')

    run.phase('covariance', note='C0 on the original model for every layer (cached)')
    cov_pairs: List[List[Any]] = read_json(os.path.join(d, 'train1.json'))
    random.Random(args.seed).shuffle(cov_pairs)
    tc: float = time.time()
    cov_all: Dict[str, torch.Tensor] = get_covariance(model, tok, cov_pairs, docid_map, all_wo, hp, args.cache_dir)
    log(f'covariance for {len(all_wo)} layers ready in {time.time() - tc:.0f}s')
    original: Dict[str, torch.Tensor] = {n: get_module(model, n).weight.detach().clone() for n in all_wo}

    run.phase('eval', note='unedited model')
    base_old: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, old_q, args.old_beams, 32 if args.old_beams <= 10 else 4)
    base_top1: Dict[str, str] = {r['qid']: r['top1'] for r in base_old}
    base_new: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, new_q, args.new_beams, 4)
    a_o: Dict[str, float] = agg(base_old, args.old_beams)
    a_n: Dict[str, float] = agg(base_new, args.new_beams)
    log(f'unedited: new R@1 {a_n["R@1"]:.3f} R@10 {a_n["R@10"]:.3f} | old R@1 {a_o["R@1"]:.3f} R@10 {a_o["R@10"]:.3f}')
    run.metrics({'config': 'unedited', 'layers': None, 'beams': args.old_beams}, 'old', a_o)
    run.metrics({'config': 'unedited', 'layers': None, 'beams': args.new_beams}, 'proxy_new', a_n)

    reqs: List[Dict[str, Any]]
    n_ok: int
    reqs, n_ok = build_requests(model, tok, items, docid_map)
    random.Random(args.seed + 1).shuffle(reqs)
    log(f'{len(reqs)} edit requests')
    t_all: float = time.time()
    i: int
    w: List[int]
    for i, w in enumerate(windows):
        eta: str = '?' if i == 0 else f'{(time.time() - t_all) / i * (len(windows) - i) / 3600:.1f}h'
        run.phase('edit', done=i, total=len(windows), note=f'layers {w[0]}-{w[-1]} · ETA {eta}')
        t0: float = time.time()
        hp.layers = w
        names: List[str] = [hp.module_tmp.format(l) + '.wo' for l in w]
        zs: torch.Tensor
        ok: torch.Tensor
        zs, ok = compute_z(model, tok, reqs, hp, verbose=False)
        t_z: float = time.time() - t0
        # edit vectors: delta = z - h at the block's last FFN output, and the share that arrives (as dome_sequential.py)
        out_name: str = hp.module_tmp.format(w[-1])
        r_texts: List[str] = [x['text'] for x in reqs]
        r_prefixes: List[List[int]] = [x['prefix'] for x in reqs]
        h_pre: torch.Tensor = collect_outputs(model, tok, r_texts, r_prefixes, [out_name], 32, 64)[out_name].float().cpu()
        t_vec: float = time.time() - t0 - t_z
        apply_dome(model, tok, reqs, zs, {n: cov_all[n] for n in names}, hp, verbose=False)
        t_edit: float = time.time() - t0 - t_vec
        h_post: torch.Tensor = collect_outputs(model, tok, r_texts, r_prefixes, [out_name], 32, 64)[out_name].float().cpu()
        delta: torch.Tensor = zs.float().cpu() - h_pre
        moved: torch.Tensor = h_post - h_pre
        d_norm: torch.Tensor = delta.norm(dim=-1)
        ev: Dict[str, Any] = {'delta_norm': dist(d_norm), 'h_norm': dist(h_pre.norm(dim=-1)),
                              'delta_over_h': dist(d_norm / h_pre.norm(dim=-1)), 'moved_norm': dist(moved.norm(dim=-1)),
                              'realised': dist((moved * delta).sum(-1) / d_norm.pow(2)),
                              'cosine_moved_delta': dist(torch.cosine_similarity(moved, delta, dim=-1)),
                              'reached_target': ok.float().mean().item()}
        ev_dir: str = os.path.join(args.run_dir, 'edit_vectors')
        os.makedirs(ev_dir, exist_ok=True)
        with open(os.path.join(ev_dir, f'L{w[0]:02d}-{w[-1]:02d}.json'), 'w') as f:
            json.dump({'layers': w, 'n_requests': len(reqs), **ev}, f, indent=2)
        del h_pre, h_post, moved, delta
        upd: Dict[str, float] = {n: (get_module(model, n).weight - original[n]).norm().item() for n in names}
        acc: float = request_accuracy(model, tok, reqs)
        new_rows: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, new_q, args.new_beams, 4)
        old_rows: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, old_q, args.old_beams, 32 if args.old_beams <= 10 else 4)
        x: Dict[str, Any]
        for x in old_rows:
            x['agree_base'] = float(x['top1'] == base_top1[x['qid']])
        a_n = agg(new_rows, args.new_beams)
        a_o = agg(old_rows, args.old_beams)
        cfg: str = f'L{w[0]}-{w[-1]}'
        base_m: Dict[str, Any] = {'config': cfg, 'layers': w, 'layer_start': w[0]}
        run.metrics({**base_m, 'beams': args.new_beams}, 'proxy_new', a_n)
        run.metrics({**base_m, 'beams': args.old_beams}, 'old', a_o)
        run.metric(**base_m, split='edit', metric='request_acc', value=acc, n=len(reqs))
        run.metric(**base_m, split='edit', metric='z_reached_target', value=ok.float().mean().item(), n=len(reqs))
        run.metric(**base_m, split='cost', metric='z_seconds', value=t_z, n=len(reqs))
        run.metric(**base_m, split='cost', metric='edit_seconds', value=t_edit, n=len(reqs))
        run.metric(**base_m, split='cost', metric='edit_vector_seconds', value=t_vec, n=len(reqs))
        k: str
        for k in ('delta_norm', 'delta_over_h', 'realised', 'cosine_moved_delta', 'moved_norm', 'h_norm'):
            run.metric(**base_m, split='edit_vector', metric=f'{k}_mean', value=ev[k]['mean'], n=len(reqs))
            run.metric(**base_m, split='edit_vector', metric=f'{k}_p50', value=ev[k]['p50'], n=len(reqs))
        run.layers([{**base_m, 'layer': int(n.split('.')[2]), 'module': n, 'update_norm': v} for n, v in upd.items()])
        run.items([{**r, **base_m, 'beams': args.new_beams} for r in new_rows])
        log(f'{cfg}: request acc {acc:.3f} | new R@1 {a_n["R@1"]:.3f} R@10 {a_n["R@10"]:.3f} (n={len(new_rows)}) | '
            f'old R@1 {a_o["R@1"]:.3f} R@10 {a_o["R@10"]:.3f} agree_base {a_o["agree_base"]:.3f} | '
            f'|delta| {ev["delta_norm"]["mean"]:.0f}, realised {ev["realised"]["mean"]:.3f} | edit {t_edit:.0f}s (z {t_z:.0f}s), total {time.time() - t0:.0f}s')
        n: str
        with torch.no_grad():
            for n in all_wo:
                get_module(model, n).weight.copy_(original[n])
        del zs
    run.finish()
    log('finished')


if __name__ == '__main__':
    main()
