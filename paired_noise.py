"""How large must a R@1 difference between two sequential runs be to mean something? No GPU.

1. Query noise: paired bootstrap over the test queries of two runs (last round, items.jsonl).
2. Seed noise: pooled standard deviation over seeds 0/1/2 of the finished 1,000-doc methods; 1.96 * sqrt(2) * sd is the
   difference two single-seed runs can show by chance.

    .venv/bin/python paired_noise.py
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

RUNS: Path = Path(__file__).resolve().parent / 'runs'
NEW: str = 'dome_e8e8481_seq_t5large_10x100_'
OLD: str = 'dome_seq_t5large_10x100_'
B: str = NEW + 'cfg_blocks_B'
REV: str = NEW + 'cfg_blocks_B_reversed'
OV4: str = NEW + 'cfg_overlap_2_6_10_14'
OV3: str = NEW + 'cfg_overlap_3_7_11'
FIX: str = NEW + 'L14-18_mom7000_scale1.75'
FIX1: str = NEW + 'L14-18_mom7000_scale1.0'
B1: str = NEW + 'blocks_B_mom7000_scale1.0'
PAIRS: List[Tuple[str, str]] = [(B, REV), (B, OV4), (B, OV3), (OV3, OV4), (B, FIX), (REV, FIX), (OV4, FIX), (OV3, FIX),
                                (B1, FIX1), (B, B1), (FIX, FIX1)]
SEEDED: Dict[str, List[str]] = {'B': [OLD + 'blocks_B' + s for s in ('', '_seed1', '_seed2')],
                                'high to low': [OLD + 'blocks_down' + s for s in ('', '_seed1', '_seed2')]}
ONESHOT: List[str] = ['dome_upstream_t5large_1000docs' + s for s in ('', '_seed1', '_seed2')]


def hits(run: str) -> Dict[str, Dict[str, int]]:
    """Round-10 R@1 hit per query id, per split."""
    out: Dict[str, Dict[str, int]] = {}
    line: str
    with open(RUNS / run / 'items.jsonl') as f:
        for line in f:
            x: dict = json.loads(line)
            if x['round'] == 10:
                out.setdefault(x['split'], {})[x['qid']] = int(x['gold_rank'] == 1)
    return out


def final_r1(run: str, split: str) -> float:
    """Full-set final R@1 from metrics.jsonl."""
    vals: List[float] = [x['value'] for x in map(json.loads, open(RUNS / run / 'metrics.jsonl'))
                         if x['split'] == split and x['metric'] == 'R@1']
    return vals[-1]


def main() -> None:
    rng: np.random.Generator = np.random.default_rng(0)
    cache: Dict[str, Dict[str, Dict[str, int]]] = {r: hits(r) for r in sorted({r for p in PAIRS for r in p})}
    print('1. query noise: R@1 difference and 95% interval (4,000 paired bootstrap samples)')
    a: str
    b: str
    split: str
    for a, b in PAIRS:
        for split in ('held_new', 'init'):
            ids: List[str] = sorted(set(cache[a][split]) & set(cache[b][split]))
            d: np.ndarray = np.array([cache[a][split][q] - cache[b][split][q] for q in ids])
            boot: np.ndarray = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
            lo: float
            hi: float
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f'{a.replace(NEW, "")} - {b.replace(NEW, "")} | {split} n={len(d)} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print('2. seed noise (full test sets)')
    for split in ('held_new_full', 'init_full'):
        var: List[float] = []
        name: str
        runs: List[str]
        for name, runs in SEEDED.items():
            v: List[float] = [final_r1(r, split) for r in runs]
            var.append(float(np.var(v, ddof=1)))
            print(split, name, [round(x, 4) for x in v], f'sd {np.std(v, ddof=1):.4f}')
        ev: List[float] = []
        run: str
        for run in ONESHOT:
            e: dict = json.load(open(next((RUNS / run).glob('edit_L14-18/eval.json'))))
            key: str = next(k for k in e if ('dev2' in k) == (split == 'held_new_full'))
            m: dict = e[key]
            ev.append(float(next(m[k] for k in m if k.lower() in ('r@1', 'hit@1', 'hits@1', 'recall@1'))))
        var.append(float(np.var(ev, ddof=1)))
        print(split, 'one-shot', [round(x, 4) for x in ev], f'sd {np.std(ev, ddof=1):.4f}')
        sd: float = float(np.sqrt(np.mean(var)))
        print(f'{split}: pooled sd {sd:.4f}; two single-seed runs differ by chance up to {1.96 * np.sqrt(2) * sd:.3f} (95%)')


if __name__ == '__main__':
    main()
