"""Tables out of spreadsheets and web pages, as text cells. Shared by the loader and the scout's probe."""

from __future__ import annotations

import io
import re
import zipfile

import pandas as pd

MAX_CELLS = 3_000_000
MAX_UNZIPPED = 300_000_000
DITTO = {"〃", "″", '"', "''", "ditto", "do.", "-do-", "same as above", "as above", "同上"}


def _clean(x) -> str:
    return re.sub(r"\s+", " ", "" if x is None else str(x)).strip()


def _header(names) -> list[str]:
    """Unique column names; an empty one becomes col_3."""
    out: list[str] = []
    for i, n in enumerate(names, 1):
        n = _clean(n) or f"col_{i}"
        base, k = n, 2
        while n in out:
            n, k = f"{base} ({k})", k + 1
        out.append(n)
    return out


def _fill_ditto(df: pd.DataFrame) -> pd.DataFrame:
    """A cell that only says "same as above" takes the value above it."""
    same = df.apply(lambda s: s.str.lower().isin(DITTO))
    same.iloc[:1] = False
    return df.mask(same).ffill().where(same, df) if same.any(axis=None) else df


def is_xlsx(raw: bytes) -> bool:
    if raw[:2] != b"PK":
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            return "xl/workbook.xml" in z.namelist()
    except zipfile.BadZipFile:
        return False


def sheets(raw: bytes, max_rows: int | None = None) -> dict[str, list[list[str]]]:
    """Every sheet's rows, values only (formulas give their stored result)."""
    from openpyxl import load_workbook

    if raw[:4] == b"\xd0\xcf\x11\xe0":
        raise ValueError("an old .xls file; only .xlsx can be read")
    if not is_xlsx(raw):
        raise ValueError("not an .xlsx file")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
            raise ValueError("the workbook is too large")
    wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    out, cells = {}, 0
    try:
        for ws in wb.worksheets:
            rows = []
            for r in ws.iter_rows(max_row=max_rows, values_only=True):
                cells += len(r)
                if cells > MAX_CELLS:
                    raise ValueError("the workbook has too many cells")
                rows.append([_clean(v) for v in r])
            out[ws.title] = rows
    finally:
        wb.close()
    return out


def sheet_frame(raw: bytes, sheet: str = "", skip: int = 0) -> pd.DataFrame:
    """One sheet with its header in the first row after `skip`. `sheet` is a regex; empty takes the first."""
    all_ = sheets(raw)
    name = next((n for n in all_ if not sheet or re.search(sheet, n, re.I)), None)
    if name is None:
        raise ValueError(f"no sheet matches {sheet!r}; the file has {list(all_)[:20]}")
    rows = all_[name][skip:]
    if not rows:
        raise ValueError(f"sheet {name!r} has no rows after skipping {skip}")
    width = max(map(len, rows))
    rows = [r + [""] * (width - len(r)) for r in rows]
    df = pd.DataFrame(rows[1:], columns=_header(rows[0]), dtype=str)
    return _fill_ditto(df[(df != "").any(axis=1)].reset_index(drop=True))


def html_tables(raw: bytes, encoding: str = "utf-8") -> list[pd.DataFrame]:
    """Every data table on a page (two or more rows and columns), with cells that span filled in."""
    from lxml import html as LH

    try:
        doc = LH.fromstring(raw.decode(encoding, errors="replace").encode(), parser=LH.HTMLParser(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 - lxml raises several kinds on odd input
        raise ValueError(f"can't read this page: {e}") from None
    out = []
    for t in doc.iter("table"):
        if any(True for _ in t.iterdescendants("table")):
            continue                                     # a layout table around others
        grid, heads, spans = [], [], {}
        for r, tr in enumerate(t.iter("tr")):
            row, col, th = [], 0, True
            for cell in [c for c in tr if c.tag in ("td", "th")]:
                while (r, col) in spans:
                    row.append(spans.pop((r, col)))
                    col += 1
                for junk in cell.xpath(".//sup|.//script|.//style"):
                    junk.drop_tree()                     # footnote marks would change the numbers
                text = _clean(cell.text_content())
                th = th and cell.tag == "th"
                cs, rs = (min(int(cell.get(k) or 1), 200) if (cell.get(k) or "1").isdigit() else 1
                          for k in ("colspan", "rowspan"))
                for _ in range(max(1, cs)):
                    row.append(text)
                    for d in range(1, max(1, rs)):
                        spans[(r + d, col)] = text
                    col += 1
            while (r, col) in spans:
                row.append(spans.pop((r, col)))
                col += 1
            if any(row):
                grid.append(row)
                heads.append(th)
        if len(grid) < 2 or max(map(len, grid)) < 2:
            continue
        width = max(map(len, grid))
        grid = [g + [""] * (width - len(g)) for g in grid]
        n = 1
        while n < len(grid) - 1 and n < 4 and heads[n]:
            n += 1                                       # several header rows: join them
        names = [" ".join(dict.fromkeys(x for x in col if x)) for col in zip(*grid[:n])]
        out.append(_fill_ditto(pd.DataFrame(grid[n:], columns=_header(names), dtype=str)))
    return out


def html_frame(raw: bytes, match: str = "", encoding: str = "utf-8") -> pd.DataFrame:
    """The first table whose header or cells match the regex `match`."""
    found = html_tables(raw, encoding)
    for df in found:
        if not match or re.search(match, " | ".join([*df.columns, *df.to_numpy().ravel()]), re.I):
            return df
    raise ValueError(f"no table matches {match!r}; the page has {len(found)}: "
                     + "; ".join(str(list(d.columns)[:8]) for d in found[:6]))
