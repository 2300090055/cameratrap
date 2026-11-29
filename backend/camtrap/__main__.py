"""CLI: python -m camtrap {reproduce|fixtures|validate|negative-tests|serve|report}"""
from __future__ import annotations

import argparse
import json
import logging


def main() -> None:
    ap = argparse.ArgumentParser(prog="camtrap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reproduce", help="one-command O2 reference reproduction")
    r.add_argument("--n-per-site", type=int, default=100)
    r.add_argument("--trials", type=int, default=30)
    f = sub.add_parser("fixtures", help="(re)generate synthetic fixtures")
    f.add_argument("--n-per-site", type=int, default=100)
    f.add_argument("--force", action="store_true")
    sub.add_parser("validate", help="validate corpus + verify manifest hashes")
    sub.add_parser("negative-tests", help="run NT-1..NT-5")
    sub.add_parser("report", help="write Markdown/HTML/CSV reports for the latest run")
    s = sub.add_parser("serve", help="run API + dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.cmd == "reproduce":
        from .experiment import reproduce
        s = reproduce(n_per_site=a.n_per_site, latency_trials=a.trials)
        print(json.dumps(s["kpi_baseline"], indent=1))
        print("selected:", s["selection"]["selected"], "| oracle agrees:", s["oracle"]["agree"])
    elif a.cmd == "fixtures":
        from .experiment import ensure_fixtures
        m = ensure_fixtures(n_per_site=a.n_per_site, force=a.force)
        print(f"{len(m['images'])} images, {len(m['annotations'])} annotations")
    elif a.cmd == "validate":
        from . import dataset
        from .config import FIXTURE_DIR
        m = dataset.load(FIXTURE_DIR)
        print(json.dumps(dataset.validate(m, FIXTURE_DIR), indent=1))
        mf = FIXTURE_DIR / "manifest.json"
        if mf.exists():
            print(json.dumps(dataset.verify_manifest(json.loads(mf.read_text()), FIXTURE_DIR), indent=1))
    elif a.cmd == "negative-tests":
        from .negative_tests import run_all
        rep = run_all()
        for t in rep["tests"]:
            print(f"{t['id']}: {'PASS' if t['passed'] else 'FAIL'} - {t['title']}")
    elif a.cmd == "report":
        from .reports import write_all
        print(json.dumps(write_all(), indent=1))
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("camtrap.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
