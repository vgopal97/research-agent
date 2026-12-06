"""catalog_search: find datasets by plain-language query before filing a data request."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")


_STOP = {"the", "and", "for", "of", "a", "an", "in", "on", "to", "by", "with", "or", "data", "per", "each"}


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def _tokens(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall((text or "").lower()) if w not in _STOP}


def catalog_search(con, query: str, limit: int = 5) -> dict:
    q = _tokens(query)
    rows = con.execute(
        "SELECT dataset, description, synonyms, columns, grain, source, markets FROM catalog").fetchall()
    scored = []
    for ds, desc, syn, cols, grain, src, mkts in rows:
        name_t, syn_t, col_t, desc_t = _tokens(ds.replace("_", " ")), _tokens(syn), _tokens(cols), _tokens(desc)
        score = 3 * len(q & name_t) + 2 * len(q & syn_t) + 2 * len(q & col_t) + len(q & desc_t)
        if score > 0:
            scored.append((score, {"dataset": ds, "description": desc, "columns": cols, "grain": grain,
                                   "source": src, "markets": mkts}))
    scored.sort(key=lambda x: -x[0])
    hits = [dict(h, score=s) for s, h in scored[:limit]]
    return {"tool": "catalog_search", "query": query, "matches": hits,
            "note": None if hits else "no matching dataset; a data request may be needed"}
