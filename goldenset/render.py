"""Fill a template with values and remember exactly where each PII value landed.

Templates use ``{NAME}``-style slots for PII and ``{name}``-style (lower case) slots for
ordinary values. The rendered text comes back with ground-truth PII spans, which is what
lets us measure the scrubber's recall and precision instead of eyeballing it.
"""
from __future__ import annotations

import random
import re

from .pii import GENERATORS, PII_TYPES

_SLOT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def render(template: str, values: dict[str, str], rng: random.Random | None = None) -> tuple[str, list[dict]]:
    """Render ``template``. Upper-case PII slots missing from ``values`` are generated with ``rng``.

    Returns ``(text, spans)`` where spans are ``{"start", "end", "kind", "value"}`` dicts.
    A PII slot may carry a suffix (``{PHONE_2}``) to place a second, different value of that kind.
    """
    out: list[str] = []
    spans: list[dict] = []
    pos = 0
    last = 0
    for m in _SLOT.finditer(template):
        out.append(template[last:m.start()])
        pos += m.start() - last
        key = m.group(1)
        kind = key.split("_")[0]
        if key in values:
            val = str(values[key])
        elif kind in PII_TYPES:
            if rng is None:
                raise ValueError(f"no value for PII slot {key} and no rng")
            val = GENERATORS[kind](rng)
            values[key] = val
        else:
            raise KeyError(key)
        if kind in PII_TYPES:
            spans.append({"start": pos, "end": pos + len(val), "kind": kind, "value": val})
        out.append(val)
        pos += len(val)
        last = m.end()
    out.append(template[last:])
    return "".join(out), spans
