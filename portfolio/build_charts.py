"""Chart data for the portfolio site (well 78B-32, the 35 held-out daily reports of D07, plus label and chart scores).

    python portfolio/build_charts.py [--out docs]     # needs only committed files; writes portfolio/site/charts_data.js
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))
from eval_charts import EVAL, score  # noqa: E402
from sensor_truth import load  # noqa: E402

OUT = (Path(sys.argv[sys.argv.index("--out") + 1]).resolve() if "--out" in sys.argv else Path(__file__).resolve().parent / "site") / "charts_data.js"
CSV = ROOT / "outputs" / "csv"


def depth_vs_time(times, cols):
    """Hourly sensor hole depth, and the extracted report MD at the time trust.py compared it with the sensor."""
    sensor, last = [], None
    for t, v in zip(times, cols["hole_depth_ft"]):
        if v is None or v < 0:
            continue
        hour = t.replace(minute=0, second=0)
        if hour != last and t.minute == 0:
            sensor.append([hour.isoformat(timespec="minutes"), round(v)])
            last = hour
    checks = json.loads((ROOT / "outputs" / "trust" / "checks.json").read_text(encoding="utf-8"))
    reports = []
    for c in checks:
        if c["check_name"] != "sensor_depth" or not c["report_id"].startswith("D07"):
            continue
        m = re.search(r"hole depth (\d+) ft at (\d\d)-(\d\d) (\d\d:\d\d)", c["evidence"])
        if m:
            t = datetime.fromisoformat(f"2021-{m[2]}-{m[3]}T{m[4]}")
            reports.append({"id": c["report_id"], "t": t.isoformat(timespec="minutes"), "md": c["value"],
                            "sensor": int(m[1]), "status": c["status"]})
    return {"sensor": sensor, "reports": reports}


def activity_hours():
    days = defaultdict(lambda: defaultdict(float))
    with open(CSV / "operations.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["report_id"].startswith("D07") and r["hours"]:
                days[r["report_date"]][r["activity"] or "other"] += float(r["hours"])
    totals = defaultdict(float)
    for d in days.values():
        for a, h in d.items():
            totals[a] += h
    top = [a for a, _ in sorted(totals.items(), key=lambda x: -x[1]) if a != "other"][:5]
    rows = []
    for day in sorted(days):
        row = {a: round(days[day].get(a, 0), 2) for a in top}
        row["other"] = round(sum(h for a, h in days[day].items() if a not in top), 2)
        rows.append({"date": day, **row})
    return {"series": top + ["other"], "days": rows, "totals": {a: round(h, 1) for a, h in totals.items()}}


def reading_errors(times, cols):
    """Error of chart readings against the sensor, % of full scale, per method (kind = reading only)."""
    out, pages = {}, None
    for name, method in (("readings_llm_axis", "Vision model (qwen2.5vl:7b)"), ("readings_vector", "Vector parser")):
        with gzip.open(EVAL / f"{name}.csv.gz", "rt", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["kind"] == "reading"]
        if pages is None:  # the vision model read sampled times on the test pages; score the parser on the same points
            pages = {(r["page"], r["time"], r["variable"]) for r in rows}
        rows = [r for r in rows if (r["page"], r["time"], r["variable"]) in pages]
        errs = [s["err_fs"] * 100 for s in score(rows, times, cols) if s["err_fs"] is not None]
        bins = [0] * 21  # 0-1 %, ..., 19-20 %, >= 20 %
        for e in errs:
            bins[min(int(e), 20)] += 1
        errs.sort()
        out[method] = {"n": len(errs), "bins": bins, "median": round(errs[len(errs) // 2], 2),
                       "within2": round(sum(e <= 2 for e in errs) / len(errs) * 100, 1)}
    return {k: out[k] for k in ("Vector parser", "Vision model (qwen2.5vl:7b)")} 


def field_accuracy():
    s = json.loads((ROOT / "outputs" / "label_scores.json").read_text(encoding="utf-8"))
    rows = [{"field": k, "n": v["fields"], "acc": v["accuracy"], "wrong": v["wrong"], "missed": v["missed"], "extra": v["extra"]}
            for k, v in s["by_field"].items() if v["fields"] >= 10]
    return sorted(rows, key=lambda r: r["acc"])


def main():
    times, cols = load()
    data = {"depth": depth_vs_time(times, cols), "activity": activity_hours(),
            "errors": reading_errors(times, cols), "fields": field_accuracy()}
    OUT.write_text("window.CHART_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"sensor points {len(data['depth']['sensor'])}, report depths {len(data['depth']['reports'])}, "
          f"days {len(data['activity']['days'])}, fields {len(data['fields'])}")
    for k, v in data["errors"].items():
        print(f"{k}: n={v['n']} median={v['median']}% within2={v['within2']}%")


if __name__ == "__main__":
    main()
