"""python wire_cli.py calibrate HISTORY.csv        agent,confidence,correct rows -> calibrators.json and a dashboard
python wire_cli.py combine CLAIMS.json [--rho R]  several agents' claims about one question -> one answer
python wire_cli.py schema                          the JSON Schema of a claim message
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from src import wire


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wire_cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("history", type=Path)
    c.add_argument("--out", type=Path, default=Path("out"))
    m = sub.add_parser("combine")
    m.add_argument("claims", type=Path)
    m.add_argument("--rho", type=float, help="error correlation between agents (default: from calibrators.json)")
    m.add_argument("--calibrators", type=Path)
    sub.add_parser("schema")
    a = p.parse_args(argv)
    if a.cmd == "schema":
        print(json.dumps(wire.JSON_SCHEMA, indent=1))
        return 0
    if a.cmd == "calibrate":
        hist: dict = {}
        with open(a.history, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                hist.setdefault(r["agent"], []).append((float(r["confidence"]), int(r["correct"])))
        cals = {ag: wire.Calibrator.fit(h).__dict__ for ag, h in hist.items()}
        rho = wire.error_correlation({ag: [y for _, y in h] for ag, h in hist.items()})
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "calibrators.json").write_text(json.dumps({"agents": cals, "rho": rho}, indent=1))
        (a.out / "confidence_dashboard.html").write_text(wire.dashboard(hist), encoding="utf-8")
        for ag, h in hist.items():
            cal = wire.Calibrator(**cals[ag])
            print(f"{ag}: ECE {wire.ece(h)} -> {wire.ece([(cal(p), y) for p, y in h])} after calibration "
                  f"({len(h)} answers)")
        print(f"error correlation between agents: {rho}; written to {a.out}")
        return 0
    claims = [wire.Claim(**c) for c in json.loads(a.claims.read_text(encoding="utf-8"))]
    rho = a.rho or 0.0
    if a.calibrators:
        d = json.loads(a.calibrators.read_text())
        rho = a.rho if a.rho is not None else d.get("rho", 0.0)
        for c in claims:
            if c.agent in d["agents"]:
                cal = wire.Calibrator(**d["agents"][c.agent])
                c.calibrated = round(cal(c.confidence), 4)
                c.low, c.high = wire.interval(c.calibrated, cal.n)
    r = wire.combine(claims, rho)
    r["decision"] = wire.decide(r["p"])
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
