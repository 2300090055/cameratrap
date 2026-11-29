"""Report generation: CP1 evidence pack (Markdown, standalone HTML, CSV)."""
from __future__ import annotations

import csv
import html
import io
import json
import time
from pathlib import Path

from .config import REPORT_DIR
from .experiment import latest_run, latest_run_dir
from .negative_tests import metric_guard


def _ci(w):
    return f"{w['value']}% [{w['lo']}, {w['hi']}] (k={w['k']}, n={w['n']})" if w and w.get("value") is not None else "n/a"


def markdown(s: dict, nt: dict | None) -> str:
    m = s["metrics"]
    g = metric_guard(m)
    L = [f"# CP1 Evidence Report — Camera-Trap Species Detection",
         f"Run `{s['run_id']}` · created {s['created']} · classifier `{s['bundle']['classifier']}@{s['bundle']['checksum']}` · "
         f"detector `{s['bundle']['detector']}` · config `{s['bundle']['config_fingerprint']}`", "",
         f"**Metric guard (NT-3): {g['decision']}** — {g['rule']}" + ("".join(f"\n- {r}" for r in g["reasons"])), "",
         "## KPI baseline (O2 reference, AC-3 unseen sites S06/S07)", "", "| KPI | Value |", "|---|---|"]
    for k, v in s["kpi_baseline"].items():
        if k == "CP2 targets":
            continue
        L.append(f"| {k} | {_ci(v) if isinstance(v, dict) else v} |")
    L += ["", "## O2 reference approaches (selection on validation site S05)", "",
          "| Approach | val top-1 | val macro recall | val rare recall | train s | infer ms/crop | size KB |", "|---|---|---|---|---|---|---|"]
    for ap, c in s["selection"]["comparison"].items():
        star = " ✅" if ap == s["selection"]["selected"] else ""
        L.append(f"| {ap}{star} | {c['val_top1']} | {c['val_macro_recall']} | {c['val_rare_recall']} | {c['train_seconds']} | {c['infer_ms_per_crop']} | {c['model_kb']} |")
    L += [f"", f"Rule: {s['selection']['rule']}", "", "## Per-class results (test)", "",
          "| Species | rare | support | recall (95% CI) | precision | AP |", "|---|---|---|---|---|---|"]
    for c, v in m["species"]["per_class"].items():
        L.append(f"| {c} | {'yes' if v['rare'] else ''} | {v['support']} | {_ci(v['recall'])} | {v['precision']['value']} | {v['ap']} |")
    L += ["", f"mAP {m['species']['mAP']}% (bootstrap 95% CI {m['species']['mAP_ci95']}) · top-1 {_ci(m['species']['top1_accuracy'])}", "",
          "## Condition slices", "", "| Condition | images | empty-filter acc | species recall | silent errors |", "|---|---|---|---|---|"]
    for c, v in m["condition_slices"].items():
        L.append(f"| {c} | {v['images']} | {_ci(v['empty_filter_accuracy'])} | {_ci(v['species_recall'])} | {v['silent_errors']} |")
    L += ["", "## Empty-frame filter (O1)", "", f"- Accuracy: {_ci(m['empty_filter']['accuracy'])}",
          f"- Confusion: {m['empty_filter']['confusion']}", f"- Animal recall: {_ci(m['empty_filter']['animal_recall'])}",
          f"- Detector AP@0.5: {m['empty_filter']['detector_ap50']}", "", "## Operational safety", ""]
    for k, v in m["operational"].items():
        L.append(f"- {k.replace('_', ' ')}: {_ci(v)}")
    ts = s["time_saved"]
    L += ["", "## Manual-review time (AC-1)", "",
          f"- Baseline {ts['baseline_s']} s → assisted {ts['assisted_s']} s for {ts['images']} images: **{ts['saved_pct']}% saved**",
          f"- Status counts: {ts['status_counts']}", f"- Assumptions: {ts['assumptions']}", "",
          "## Latency (KPI-6, warmed, monotonic clock)", "", "| Condition | p50 | p95 | p99 | n |", "|---|---|---|---|---|"]
    for c, v in s["latency"]["per_condition"].items():
        L.append(f"| {c} | {v['p50']} | {v['p95']} | {v['p99']} | {v['n']} |")
    rp = s["resource_profile"]
    L += ["", "## Resource profile (AC-4 envelope)", ""] + [f"- {k}: {v}" for k, v in rp.items()]
    L += ["", "## Independent oracle", "", f"- Agrees with metrics module: **{s['oracle']['agree']}**"]
    if nt:
        L += ["", f"## Negative tests ({nt['passed']}/{nt['total']} passed)", "", "| ID | Title | Result | Observed | Recovery s |", "|---|---|---|---|---|"]
        for t in nt["tests"]:
            L.append(f"| {t['id']} | {t['title']} | {'PASS' if t['passed'] else 'FAIL'} | {t['observed']} | {t['recovery']['recovery_seconds']} |")
    L += ["", "## Limitations", "",
          "- Evidence corpus is synthetic (LILA-style schema); real-data figures require running `scripts/ingest_lila.py` on a LILA BC subset.",
          "- Lightweight CPU detector used unless MegaDetector is installed; night (IR) frames remain the weakest condition.",
          "- Rare-species recall is the open problem handed to CP2 (O3)."]
    return "\n".join(L)


def html_report(md_text: str) -> str:
    # minimal Markdown -> HTML (tables, headings, bullets, bold, code) - no external deps
    import re
    out, in_table, in_list = [], False, False
    for line in md_text.splitlines():
        esc = html.escape(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
        if line.startswith("|"):
            cells = [c.strip() for c in esc.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            if not in_table:
                out.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>"); in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{esc[2:]}</li>"); continue
        if in_list:
            out.append("</ul>"); in_list = False
        if line.startswith("## "):
            out.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{esc[2:]}</h1>")
        elif line.strip():
            out.append(f"<p>{esc}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    css = ("body{font-family:Inter,system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#1b2a22;line-height:1.5}"
           "h1{color:#14532d}h2{border-bottom:2px solid #d1fae5;padding-bottom:4px;margin-top:32px}"
           "table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d6e4da;padding:6px 8px;text-align:left}"
           "th{background:#ecfdf5}code{background:#f1f5f2;padding:1px 4px;border-radius:4px}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>CP1 Evidence Report</title><style>{css}</style></head><body>{''.join(out)}</body></html>"


def per_class_csv(s: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["species", "rare", "support", "recall", "recall_lo", "recall_hi", "precision", "ap"])
    for c, v in s["metrics"]["species"]["per_class"].items():
        w.writerow([c, v["rare"], v["support"], v["recall"]["value"], v["recall"]["lo"], v["recall"]["hi"], v["precision"]["value"], v["ap"]])
    return buf.getvalue()


def failure_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    cols = ["image_id", "site", "condition", "kind", "expected", "observed", "confidence", "status", "flags", "config", "classifier"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({**{k: r.get(k) for k in cols}, "flags": ";".join(r.get("flags", []))})
    return buf.getvalue()


def write_all() -> dict:
    s = latest_run()
    if not s:
        raise RuntimeError("no run yet - run reproduce first")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ntp = REPORT_DIR / "negative_tests.json"
    nt = json.loads(ntp.read_text()) if ntp.exists() else None
    md = markdown(s, nt)
    fl = json.loads((latest_run_dir() / "failure_log.json").read_text())
    files = {
        "cp1_evidence_report.md": md,
        "cp1_evidence_report.html": html_report(md),
        "per_class_metrics.csv": per_class_csv(s),
        "failure_log.csv": failure_csv(fl),
        "kpi_baseline.json": json.dumps(s["kpi_baseline"], indent=1),
        "resource_profile.json": json.dumps(s["resource_profile"], indent=1),
    }
    for name, content in files.items():
        (REPORT_DIR / name).write_text(content)
    return {"run_id": s["run_id"], "files": sorted(files), "dir": str(REPORT_DIR), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
