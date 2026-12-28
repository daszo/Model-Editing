"""Re-score saved rounds of a dome_sequential.py run (--save_round_weights) at 100 beams: full dev1 (old docs) and the
dev2 queries of every doc edited up to that round. No editing; same evaluate() and agg() as the run's own final eval.

    .venv/bin/python eval_saved_rounds.py --src_run runs/<run> --run_dir runs/<run>_100beams --rounds 2 3 4
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import torch

from dome_sequential import agg, build_docid_trie, evaluate, get_module, load_docid_map, read_json
from runlib import Run
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main() -> None:
    p: argparse.ArgumentParser = argparse.ArgumentParser()
    p.add_argument('--src_run', required=True)
    p.add_argument('--run_dir', required=True)
    p.add_argument('--rounds', type=int, nargs='+', required=True)
    p.add_argument('--beams', type=int, default=100)
    p.add_argument('--skip_final_check', action='store_true',
                   help='for a run stopped before its last round (no model_final): skip the model_final check and take '
                        'the edited weight names from the last requested round')
    args: argparse.Namespace = p.parse_args()
    with open(os.path.join(args.src_run, 'run.json')) as f:
        src: Dict[str, Any] = json.load(f)['config']
    run: Run = Run.start(args.run_dir, kind='dome_sequential_eval', argv=sys.argv, config=vars(args),
                         question=f'{args.src_run}: full 100-beam scores after each intermediate round',
                         logs=['logs/main.log'])
    tok: Any = AutoTokenizer.from_pretrained(src['model_path'])
    model: Any = AutoModelForSeq2SeqLM.from_pretrained(src['model_path'])

    if args.skip_final_check:
        last_s: Dict[str, torch.Tensor] = torch.load(os.path.join(args.src_run, 'round_weights', f'round{max(args.rounds):03d}.pt'))
        original_s: Dict[str, torch.Tensor] = {m: get_module(model, m).weight.detach().clone() for m in last_s}
    last: Dict[str, torch.Tensor] = {} if args.skip_final_check else \
        torch.load(os.path.join(args.src_run, 'round_weights', f'round{src["rounds"]:03d}.pt'))
    final: Any = None if args.skip_final_check else AutoModelForSeq2SeqLM.from_pretrained(os.path.join(args.src_run, 'model_final'))
    final_sd: Dict[str, torch.Tensor] = {} if final is None else final.state_dict()
    base_sd: Dict[str, torch.Tensor] = model.state_dict()
    k: str
    for k in ([] if args.skip_final_check else base_sd):
        n: str = k.removesuffix('.weight')
        assert torch.equal(final_sd[k], last[n] if n in last else base_sd[k]), f'saved weights differ from final: {k}'
    print('check skipped (--skip_final_check)' if args.skip_final_check else
          'check ok: original model + saved weights of the last round == model_final', flush=True)
    del final, final_sd, base_sd
    original: Dict[str, torch.Tensor] = original_s if args.skip_final_check else \
        {m: get_module(model, m).weight.detach().clone() for m in last}
    model = model.cuda().eval()

    d: str = src['data_dir']
    docid_map: Dict[int, List[int]] = load_docid_map([os.path.join(d, 'corpus_docids_rq_1.json'),
                                                      os.path.join(d, 'corpus_docids_rq_2.json')])
    trie: Any = build_docid_trie(tok, docid_map, model.config.decoder_start_token_id)
    dev1: List[List[Any]] = read_json(os.path.join(d, 'dev1.json'))
    dev2: List[List[Any]] = read_json(os.path.join(d, 'dev2.json'))
    old: List[Dict[str, Any]] = [{'qid': f'dev1_{i}', 'query': x[0], 'docid': int(x[1]), 'split': 'init_full'}
                                 for i, x in enumerate(dev1)]
    # new-doc queries and the round that added each doc: taken from the source run's own round-0 rows
    new: List[Dict[str, Any]] = []
    line: str
    with open(os.path.join(args.src_run, 'items.jsonl')) as f:
        for line in f:
            x: Dict[str, Any] = json.loads(line)
            if x['round'] == 0 and x['split'] == 'held_new':
                q: List[Any] = dev2[int(x['qid'].split('_')[1])]
                assert int(q[1]) == x['docid']
                new.append({'qid': x['qid'], 'query': q[0], 'docid': x['docid'], 'split': 'held_new_full',
                            'doc_round': x['doc_round']})
    i: int
    r: int
    for i, r in enumerate(args.rounds):
        t0: float = time.time()
        run.phase('eval', done=i, total=len(args.rounds), note=f'round {r}')
        saved: Dict[str, torch.Tensor] = torch.load(os.path.join(args.src_run, 'round_weights', f'round{r:03d}.pt'))
        m: str
        with torch.no_grad():
            for m in original:
                get_module(model, m).weight.copy_(saved.get(m, original[m]))
        part: List[Dict[str, Any]]
        out: List[str] = []
        for part in (old, [y for y in new if y['doc_round'] <= r]):
            rows: List[Dict[str, Any]] = evaluate(model, tok, trie, docid_map, part, args.beams, 4)
            a: Dict[str, float] = agg(rows, args.beams)
            v: float
            for k, v in a.items():
                run.metric(method='dome_additive', selector='patching', config=f'round{r:03d}', round=r,
                           split=part[0]['split'], metric=k, value=v, n=len(rows), beams=args.beams)
            run.items([{**y, 'round': r, 'beams': args.beams} for y in rows])
            out.append(f'{part[0]["split"]} n={len(rows)} R@1 {a["R@1"]:.3f} R@10 {a["R@10"]:.3f}')
        print(time.strftime('[%H:%M:%S]'), f'ROUND {r}: ' + ' | '.join(out) + f' | {time.time() - t0:.0f}s', flush=True)
    run.finish()
    print('finished', flush=True)


if __name__ == '__main__':
    main()
