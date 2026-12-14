"""Stratified sampling with a fixed allocation and template balancing.

The 500 items are split over 4 tasks x 3 difficulties = 12 strata. ``allocate`` spreads the total
evenly with the largest-remainder method, so 500 becomes 42 per stratum in 8 strata and 41 in 4
(which 4 is fixed by stratum order, not by chance). Inside a stratum, items are drawn round-robin
across templates so no single template dominates, with an optional per-task cap on items per template.
"""
from __future__ import annotations

import random
from collections import defaultdict


def allocate(total: int, strata: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    base, rem = divmod(total, len(strata))
    return {s: base + (1 if i < rem else 0) for i, s in enumerate(strata)}


def stratified_sample(
    items: list[dict], allocation: dict[tuple[str, str], int], seed: int, max_per_template: dict[str, int] | None = None
) -> list[dict]:
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for it in items:
        by_stratum[(it["task"], it["difficulty"])].append(it)
    chosen: list[dict] = []
    for stratum, n in allocation.items():
        pool = sorted(by_stratum.get(stratum, []), key=lambda x: x["id"])
        groups: dict[str, list[dict]] = defaultdict(list)
        for it in pool:
            groups[it["template_id"]].append(it)
        order = sorted(groups)
        rng.shuffle(order)
        for g in order:
            rng.shuffle(groups[g])
        cap = (max_per_template or {}).get(stratum[0])
        picked: list[dict] = []
        used: dict[str, int] = defaultdict(int)
        while len(picked) < n:
            progressed = False
            for g in order:
                if len(picked) >= n:
                    break
                if cap is not None and used[g] >= cap:
                    continue
                if groups[g]:
                    picked.append(groups[g].pop())
                    used[g] += 1
                    progressed = True
            if not progressed:
                raise ValueError(f"stratum {stratum}: only {len(picked)} eligible items for a target of {n}")
        chosen.extend(sorted(picked, key=lambda x: x["id"]))
    return chosen
