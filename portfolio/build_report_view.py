"""Build the "report to data" view of the portfolio site.

For each hand-labelled held-out report: render its PDF pages to PNG, find where each extracted value sits on the
page (PyMuPDF text search, row-anchored for tables), and mark every field with the scorer's own verdict against
the engineer's label (prototype/score_labels.py), so the site shows the same numbers as the paper.

    python portfolio/build_report_view.py [--out docs]   # needs data/raw (python data/download_forge.py)

Writes portfolio/site/img/*.png and portfolio/site/report_data.js. Dev reports (D01, D02, D05) are never included.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))
from make_label_page import DEPTH, HEADER, TABLES  # noqa: E402
from run_prototype import DOCS, RAW  # noqa: E402
from score_labels import LABELS, NOT_IN_SCHEMA, model_fields, match_rows, outcome  # noqa: E402

SITE = Path(sys.argv[sys.argv.index("--out") + 1]).resolve() if "--out" in sys.argv else Path(__file__).resolve().parent / "site"
IMG = SITE / "img"
DEV = {"D01", "D02", "D05"}
ZOOM = 2.0
CLASSIFIED = {("operations", "activity"), ("operations", "is_npt")}  # model judgements, not text on the page
FRAC = re.compile(r"^(\d+)[- ](\d+)/(\d+)$")
TABLE_NAMES = {"operations": "Time log", "casing": "Casing", "mud": "Mud", "bits": "Bits", "bha": "BHA", "surveys": "Surveys"}


def num(tok: str):
    t = tok.strip().strip("'\"()[],;:").replace(",", "")
    t = re.sub(r"(ft|ppg|in|hrs?|%)$", "", t, flags=re.I).strip("'\"")
    m = FRAC.match(t)
    if m:
        return int(m[1]) + int(m[2]) / int(m[3])
    try:
        return float(t)
    except ValueError:
        return None


class Page:
    def __init__(self, page: fitz.Page, index: int):
        self.page, self.index = page, index
        self.words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, wno
        self.nums = []  # (value, rect)
        for i, w in enumerate(self.words):
            v = num(w[4])
            if v is not None:
                self.nums.append((v, fitz.Rect(w[:4])))
            if i + 1 < len(self.words) and re.fullmatch(r"\d+/\d+\S*", self.words[i + 1][4]):  # "10 5/8"
                v = num(w[4] + " " + self.words[i + 1][4])
                if v is not None:
                    self.nums.append((v, fitz.Rect(w[:4]) | fitz.Rect(self.words[i + 1][:4])))

    def find(self, field: str, value: str) -> list[fitz.Rect]:
        if not value:
            return []
        if field == "report_date":
            d = date.fromisoformat(value)
            hits = []
            for s in (f"{d.month}/{d.day}/{d.year}", f"{d.month:02d}/{d.day:02d}/{d.year}", d.strftime("%b %d, %Y"),
                      d.strftime("%d-%b-%Y"), f"{d.month}/{d.day}/{d.year % 100}", value):
                hits += self.page.search_for(s)
            return hits
        v = num(value) if not re.fullmatch(r"\d{1,2}:\d{2}", value) else None
        if v is not None and not re.search(r"[A-Za-z]", value):
            return [r for x, r in self.nums if abs(x - v) < 1e-6]
        return self.page.search_for(value)


def locate_row(pages: list[Page], fields: dict[str, str], anchor_text: str = "") -> dict[str, tuple]:
    """field -> (page index, rect). Picks the line (page, y) that the most fields agree on."""
    cands = {f: [(p.index, r) for p in pages for r in p.find(f, v)] for f, v in fields.items()}
    if anchor_text:
        words = anchor_text.split()
        for n in (len(words), 8, 5):
            hit = [(p.index, r) for p in pages for r in p.page.search_for(" ".join(words[:n]))]
            if hit:
                cands["description"] = hit[:1]
                break
    ys = {(pi, round((r.y0 + r.y1) / 2)) for c in cands.values() for pi, r in c}
    best, score = None, 0
    for pi, y in ys:
        s = sum(any(p == pi and abs((r.y0 + r.y1) / 2 - y) <= 4 for p, r in c) for c in cands.values())
        s += 2 * any(p == pi and abs((r.y0 + r.y1) / 2 - y) <= 4 for p, r in cands.get("description", []))
        if s > score:
            best, score = (pi, y), s
    out = {}
    if best and (score > 1 or len(cands) == 1):
        pi, y = best
        for f, c in cands.items():
            near = [r for p, r in c if p == pi and abs((r.y0 + r.y1) / 2 - y) <= 4]
            if near:
                out[f] = (pi, near[0])
            elif f == "description":
                out[f] = c[0]
    return out


def box(hit):
    if not hit:
        return None
    pi, r = hit
    return [pi, round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)]


def build_report(rid: str, lab: dict, docs: dict) -> dict:
    rep = json.loads((ROOT / "data" / "processed" / rid.split("_")[0] / "reports" / f"{rid}.json").read_text(encoding="utf-8"))
    pdf = fitz.open(RAW / docs[rep["doc_id"]]["path"])
    pages, images = [], []
    for i, pno in enumerate(rep["pages"]):
        pg = pdf[pno - 1]
        pages.append(Page(pg, i))
        name = f"{rid}_p{pno}.png"
        pg.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM)).save(IMG / name)
        images.append({"src": f"img/{name}", "w": pg.rect.width, "h": pg.rect.height, "page": pno})
    mod = model_fields(rid)

    header = []
    for f in HEADER + DEPTH:
        m, l = mod["header"][f], lab["header"].get(f, "")
        hit = next(iter(locate_row(pages, {f: m}).values()), None) if m else None
        header.append({"field": f, "model": m, "label": l, "verdict": outcome(l, m), "box": box(hit)})

    tables = []
    for t, cols in TABLES.items():
        cols = [c for c in cols if (t, c) not in NOT_IN_SCHEMA]
        mrows, lrows = mod["tables"][t], lab["tables"].get(t, [])
        raw = rep["data"][t]
        pair = match_rows(lrows, mrows, cols)
        inv = {m: li for li, m in pair.items()}
        rows = []
        for mi, mrow in enumerate(mrows):
            lrow = lrows[inv[mi]] if mi in inv else {c: "" for c in cols}
            text_fields = {c: mrow[c] for c in cols if mrow[c] and (t, c) not in CLASSIFIED}
            hits = locate_row(pages, text_fields, raw[mi].get("description", "") if t == "operations" else "")
            rows.append({
                "removed": mi not in inv and bool(lrows or t != "bha"),
                "description": raw[mi].get("description", "") if t == "operations" else "",
                "desc_box": box(hits.get("description")),
                "cells": [{"field": c, "model": mrow[c], "label": lrow.get(c, ""), "verdict": outcome(lrow.get(c, ""), mrow[c]),
                           "classified": (t, c) in CLASSIFIED, "box": box(hits.get(c))}
                          for c in cols if mi in inv or mrow[c]],  # the scorer counts only filled fields of removed rows
            })
        for li, lrow in enumerate(lrows):  # rows the labeller added that the model missed
            if li not in pair:
                rows.append({"removed": False, "added": True, "description": "", "desc_box": None,
                             "cells": [{"field": c, "model": "", "label": lrow.get(c, ""), "verdict": outcome(lrow.get(c, ""), ""),
                                        "classified": (t, c) in CLASSIFIED, "box": None} for c in cols]})
        if rows:
            tables.append({"table": t, "name": TABLE_NAMES[t], "cols": cols, "scored": t != "bha", "rows": rows})

    return {"id": rid, "doc": rep["doc_id"], "well": rep["well"], "date": rep["data"]["header"].get("report_date"),
            "type": rep["data"]["header"].get("report_type"), "summary": rep["data"].get("summary", ""),
            "images": images, "header": header, "tables": tables}


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    docs = {d["id"]: d for d in DOCS}
    reports = []
    for f in sorted(LABELS.glob("*.json")):
        rid = f.stem
        if rid.split("_")[0] in DEV:
            continue
        lab = json.loads(f.read_text(encoding="utf-8"))
        reports.append(build_report(rid, lab, docs))
        r = reports[-1]
        cells = [c for c in r["header"]] + [c for t in r["tables"] for row in t["rows"] for c in row["cells"]]
        located = sum(1 for c in cells if c["model"] and not c.get("classified") and c["box"])
        textual = sum(1 for c in cells if c["model"] and not c.get("classified"))
        print(f"{rid}: {len(r['images'])} pages, {located}/{textual} values located")
    scores = json.loads((ROOT / "outputs" / "label_scores.json").read_text(encoding="utf-8"))
    out = {"reports": reports, "totals": scores["total"], "by_table": scores["by_table"]}
    (SITE / "report_data.js").write_text("window.REPORT_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {len(reports)} reports to {SITE / 'report_data.js'}")


if __name__ == "__main__":
    main()
