import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wire_cli  # noqa: E402
from src import wire  # noqa: E402


def overconfident(n=400, seed=1):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        true_p = rng.uniform(0.4, 0.9)
        stated = min(0.99, true_p + 0.15)
        out.append((stated, int(rng.random() < true_p)))
    return out


def test_message_round_trip_and_carriers():
    c = wire.Claim("a", "Paris", 0.9, evidence=["W1"])
    back = wire.Claim.from_json(c.to_json())
    assert back == c
    assert wire.to_mcp_content(c)["annotations"]["uncertainty_wire"]["confidence"] == 0.9
    assert wire.to_a2a_part(c)["kind"] == "data"
    with pytest.raises(ValueError):
        wire.Claim("a", "x", 1.5).to_json()
    with pytest.raises(ValueError):
        wire.Claim.from_json('{"agent": "a"}')


def test_calibration_fixes_overconfidence():
    h = overconfident()
    cal = wire.Calibrator.fit(h)
    assert cal.n == 400 and wire.ece([(cal(p), y) for p, y in h]) < wire.ece(h)
    assert wire.Calibrator.fit(h[:5])(0.8) == pytest.approx(0.8)
    lo, hi = wire.interval(0.7, 50)
    assert lo < 0.7 < hi and wire.interval(0.7, 0) == (0.0, 1.0)


def test_combining_respects_correlation():
    cs = [wire.Claim(f"a{i}", "yes", 0.8) for i in range(3)]
    indep = wire.combine(cs, rho=0.0)
    copies = wire.combine(cs, rho=1.0)
    assert indep["p"] > copies["p"] and copies["p"] == pytest.approx(0.8, abs=1e-3)
    split = wire.combine([wire.Claim("a", "yes", 0.9), wire.Claim("b", "no", 0.6)])
    assert split["answer"] == "yes" and "no" in split["alternatives"]
    assert wire.decide(0.9) == "act" and wire.decide(0.7) == "ask_bigger_model" and wire.decide(0.3) == "ask_person"
    assert wire.error_correlation({"a": [1, 0, 1, 0, 1], "b": [1, 0, 1, 0, 1]}) == pytest.approx(1.0)
    assert wire.sampled_agreement(["Paris", "paris", "Lyon", "Paris"]) == ("Paris", 0.75)


def test_monitoring_and_cli(tmp_path, capsys):
    good = [(p, 1 if p > 0.5 else 0) for p in [0.1, 0.9] * 50]
    assert wire.drift(good, overconfident())["alert"]
    assert wire.reliability_svg({"a": good}).startswith("<svg") and "ECE" in wire.dashboard({"a": good})
    csv = tmp_path / "h.csv"
    rows = ["agent,confidence,correct"] + [f"a,{p},{y}" for p, y in overconfident(100)] + \
        [f"b,{p},{y}" for p, y in overconfident(100, 2)]
    csv.write_text("\n".join(rows))
    assert wire_cli.main(["calibrate", str(csv), "--out", str(tmp_path)]) == 0
    claims = tmp_path / "c.json"
    claims.write_text(json.dumps([{"agent": "a", "answer": "yes", "confidence": 0.9},
                                  {"agent": "b", "answer": "yes", "confidence": 0.8}]))
    assert wire_cli.main(["combine", str(claims), "--calibrators", str(tmp_path / "calibrators.json")]) == 0
    out = capsys.readouterr().out
    assert '"decision"' in out
    assert wire_cli.main(["schema"]) == 0
