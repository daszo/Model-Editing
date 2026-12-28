"""Of the new-doc test queries a sequential run got right right after their doc's edit round, the share still right later.

Reads items.jsonl of one or more runs of the same sequence (e.g. a run and its --resume_from continuation); for each round
the latest run that scored it wins. Right = gold docID ranked 1 (R@1) or in the top 10 (R@10), at the run's beams.
"""
import argparse
import collections
import json
import os
from typing import Any, Dict, List, Tuple

if __name__ == '__main__':
    p: argparse.ArgumentParser = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', help='run dirs, earliest first')
    p.add_argument('--k', type=int, nargs='+', default=[1, 10])
    p.add_argument('--ages', type=int, nargs='+', default=[1, 2, 5, 10, 20, 30, 40])
    args: argparse.Namespace = p.parse_args()
    rank: Dict[Tuple[str, int], int] = {}      # (qid, round) -> gold rank (0 / None = not in beams)
    doc_round: Dict[str, int] = {}
    d: str
    for d in args.runs:
        line: str
        with open(os.path.join(d, 'items.jsonl')) as f:
            for line in f:
                x: Dict[str, Any] = json.loads(line)
                if x.get('split') != 'held_new' or not isinstance(x.get('round'), int) or x['round'] < 1:
                    continue
                doc_round[x['qid']] = x['doc_round']
                rank[(x['qid'], x['round'])] = x.get('gold_rank') or 10 ** 9
    last: int = max(r for _, r in rank)
    print(f'{len(doc_round)} queries, rounds 1..{last}')
    k: int
    for k in args.k:
        print(f'\n== R@{k}: right right after the edit, and still right N rounds later')
        right_after: List[str] = [q for q, r0 in doc_round.items() if (q, r0) in rank and rank[(q, r0)] <= k]
        n_after: int = len([q for q, r0 in doc_round.items() if (q, r0) in rank])
        print(f'right right after the edit: {len(right_after)}/{n_after} = {len(right_after) / n_after:.3f}')
        a: int
        for a in args.ages:
            have: List[str] = [q for q in right_after if (q, doc_round[q] + a) in rank]
            if not have:
                continue
            kept: int = sum(rank[(q, doc_round[q] + a)] <= k for q in have)
            print(f'  {a:>3} rounds later: {kept}/{len(have)} = {kept / len(have):.3f}')
        # at the last scored round, split by when the doc was edited
        by: Dict[int, List[int]] = collections.defaultdict(list)
        q: str
        for q in right_after:
            if (q, last) in rank:
                by[(doc_round[q] - 1) // 10].append(int(rank[(q, last)] <= k))
        print(f'  at round {last}, by edit round: ' + ', '.join(
            f'{10 * b + 1}-{10 * b + 10}: {sum(v) / len(v):.2f} (n={len(v)})' for b, v in sorted(by.items())))
