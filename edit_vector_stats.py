#!/usr/bin/env python3
"""Size of the DOME edit vectors of a finished one-shot run, and how much of them the weight update realised.

    .venv/bin/python edit_vector_stats.py runs/dome_upstream_t5large_100docs/edit_L14-18 [--limit N]

For every edit request, at the last edited layer's FFN output (d_model values):
    h       output of the unedited model
    z       cached target (<run>/z), so delta = z - h is the edit vector
    h_edit  output of the edited model
    realised = <h_edit - h, delta> / |delta|^2   (1 = the edit arrived fully, 0 = not at all)
Read-only towards the run except for <run>/edit_vector_stats.json. The requests are rebuilt as in
DOME/scripts/run_dome.py (same seed and order). Check: DOME logs |resid| at the first layer, which is
mean |delta| / number of layers; the script stops if the rebuilt vectors do not match it.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ME: str = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('DOME_DIR', os.path.join(ME, '..', 'DOME')))
from dome.editor import build_requests, request_accuracy  # noqa: E402
from dome.nethook import collect_outputs  # noqa: E402
from dome.utils import load_docid_map, read_json, set_seed  # noqa: E402


def rebuild_requests(model: Any, tokenizer: Any, a: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The run's edit requests, in the order of its cached edit vectors (mirrors run_dome.main)."""
    d: str = a['data_dir']
    docid_map: Any = load_docid_map([os.path.join(d, f'corpus_docids_rq_{i}.json') for i in (1, 2)])
    n_old: int = len(read_json(os.path.join(d, 'corpus1.json')))
    new_docs: List[str] = read_json(os.path.join(d, 'corpus2.json'))
    pseudo: Dict[int, List[str]] = defaultdict(list)
    q: str
    idx: int
    for q, idx in read_json(os.path.join(d, 'train2.json.qg.json')):
        pseudo[int(idx)].append(q)
    pool: List[int] = list(range(len(new_docs)))
    if a['sample_from'] == 'dev2':
        pool = sorted({int(x[1]) - n_old for x in read_json(os.path.join(d, 'dev2.json'))})
    items: List[Tuple[str, int]] = []
    i: int
    for i in sorted(random.sample(pool, min(a['num_docs'], len(pool)))):
        items.append((new_docs[i], n_old + i))
        items += [(q, n_old + i) for q in pseudo[n_old + i][:a['pseudo_num']]]
    requests: List[Dict[str, Any]] = build_requests(model, tokenizer, items, docid_map, a['max_len'])[0]
    random.shuffle(requests)
    return requests


def dist(x: torch.Tensor) -> Dict[str, float]:
    x = x.double()
    out: Dict[str, float] = {'mean': x.mean().item(), 'std': x.std().item()}
    p: float
    for p in (0.05, 0.5, 0.95):
        out[f'p{int(p * 100)}'] = x.kthvalue(max(1, int(round(p * len(x))))).values.item()
    return out


def main() -> None:
    p: argparse.ArgumentParser = argparse.ArgumentParser()
    p.add_argument('edit_dir')
    p.add_argument('--limit', type=int, default=None, help='measure only the first N requests (they are shuffled)')
    p.add_argument('--batch_size', type=int, default=64)
    args: argparse.Namespace = p.parse_args()
    e: str = os.path.abspath(args.edit_dir)
    cfg: Dict[str, Any] = json.load(open(os.path.join(e, 'edit_config.json')))
    a: Dict[str, Any] = cfg['args']
    layers: List[int] = cfg['hparams']['layers']
    out_name: str = cfg['hparams']['module_tmp'].format(layers[-1])

    set_seed(a['seed'])
    tokenizer: Any = AutoTokenizer.from_pretrained(a['model_path'])
    model: Any = AutoModelForSeq2SeqLM.from_pretrained(a['model_path']).cuda().eval()
    requests: List[Dict[str, Any]] = rebuild_requests(model, tokenizer, a)
    n_req: int = len(requests)
    shard: Dict[str, Any] = torch.load(os.path.join(e, 'z', 'z_0_of_1.pt'), map_location='cpu')
    if len(shard['zs']) != n_req:
        sys.exit(f'{n_req} rebuilt requests but {len(shard["zs"])} cached edit vectors')
    requests = requests[:args.limit]
    z: torch.Tensor = shard['zs'][:len(requests)].float()
    texts: List[str] = [r['text'] for r in requests]
    prefixes: List[List[int]] = [r['prefix'] for r in requests]

    def outputs(m: Any) -> torch.Tensor:
        return collect_outputs(m, tokenizer, texts, prefixes, [out_name], a['max_len'], args.batch_size)[out_name].float().cpu()

    h: torch.Tensor = outputs(model)
    delta: torch.Tensor = z - h
    norm: torch.Tensor = delta.norm(dim=-1)

    log: str = open(os.path.join(os.path.dirname(e), 'logs', 'main.log'), errors='replace').read()
    upd: List[Tuple[str, str, str, str]] = re.findall(
        rf'^layer ({"|".join(map(str, layers))}): \|resid\| ([\d.]+) \|upd\| ([\d.]+) \|W\| ([\d.]+)', log, re.M)[:len(layers)]
    logged: float = float(upd[0][1]) * len(layers)
    mean: float = norm.mean().item()
    print(f'{len(requests)}/{n_req} requests; mean |delta| {mean:.1f}, from the DOME log {logged:.1f}')
    if abs(mean / logged - 1) > (0.002 if args.limit is None else 0.05):
        sys.exit('MISMATCH with the DOME log: requests and edit vectors are not aligned')

    del model
    torch.cuda.empty_cache()
    edited: Any = AutoModelForSeq2SeqLM.from_pretrained(e).cuda().eval()
    moved: torch.Tensor = outputs(edited) - h
    acc: float = request_accuracy(edited, tokenizer, requests, a['max_len'])
    res: Dict[str, Any] = {
        'command': ' '.join(sys.argv),
        'git_sha': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ME, capture_output=True, text=True).stdout.strip(),
        'num_docs': a['num_docs'], 'num_requests': n_req, 'measured_requests': len(requests),
        'layers': layers, 'request_accuracy': acc,
        'edit_vector_reached_target': shard['ok'].float().mean().item(),
        'delta_norm': dist(norm), 'h_norm': dist(h.norm(dim=-1)), 'z_norm': dist(z.norm(dim=-1)),
        'delta_over_h': dist(norm / h.norm(dim=-1)),
        'moved_norm': dist(moved.norm(dim=-1)),
        'realised': dist((moved * delta).sum(-1) / norm.pow(2)),
        'cosine_moved_delta': dist(torch.cosine_similarity(moved, delta, dim=-1)),
        'update_norm_per_layer': {u[0]: float(u[2]) for u in upd},
    }
    with open(os.path.join(e, 'edit_vector_stats.json' if args.limit is None else 'edit_vector_stats_limit.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
