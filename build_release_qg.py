"""Build data/nq320k_release_full: the release data plus pseudo-queries for its old docs.

The t5-large release has no train1.json.qg.json. Its docs are the same NQ320k docs as ours in another
order, so our docTTTTTquery pseudo-queries are carried over. Docs are matched by the train/dev
queries they share (the query sets are identical), used for matching only. The release files are symlinked.
"""
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List

ME: str = os.path.dirname(os.path.abspath(__file__))
REL: str = os.path.join(ME, 'data/nq320k_release')
OURS: str = os.path.join(ME, 'data/nq320k')
OUT: str = os.path.join(ME, 'data/nq320k_release_full')


def load(d: str, *names: str) -> List[Any]:
    return [x for n in names for x in json.load(open(os.path.join(d, n)))]


def key(q: Any) -> str:
    return str(q).strip().lower()


def main() -> None:
    n_old: int = len(load(REL, 'corpus1.json'))
    ours_of: Dict[str, set] = defaultdict(set)
    votes: Dict[int, Counter] = defaultdict(Counter)
    qg: Dict[int, List[str]] = defaultdict(list)
    q: Any
    d: Any
    for q, d in load(OURS, 'train1.json', 'train2.json', 'dev1.json', 'dev2.json'):
        ours_of[key(q)].add(int(d))
    for q, d in load(REL, 'train1.json', 'dev1.json', 'dev2.json'):
        o: int
        for o in ours_of[key(q)]:
            votes[int(d)][o] += 1
    for q, d in load(OURS, 'train1.json.qg.json', 'train2.json.qg.json'):
        qg[int(d)].append(q)
    out: List[List[Any]] = []
    used: Counter = Counter()
    ties: int = 0
    i: int
    for i in range(n_old):
        top: List[Any] = votes[i].most_common(2)
        assert top, f'old doc {i} has no match'
        ties += len(top) > 1 and top[0][1] == top[1][1]
        used[top[0][0]] += 1
        out += [[t, i] for t in qg[top[0][0]]]
    os.makedirs(OUT, exist_ok=True)
    name: str
    for name in os.listdir(REL):
        link: str = os.path.join(OUT, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(REL, name), link)
    with open(os.path.join(OUT, 'train1.json.qg.json'), 'w') as f:
        json.dump(out, f)
    print(f'{n_old} old docs, {len(out)} pseudo-queries, {len({x[1] for x in out})} docs covered, '
          f'{ties} tied matches, {sum(v for v in used.values() if v > 1)} docs sharing a source doc')


if __name__ == '__main__':
    main()
