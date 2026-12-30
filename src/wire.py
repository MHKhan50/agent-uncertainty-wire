"""The uncertainty wire for real agents: a standard confidence message, calibration from an agent's own history,
combining several agents' confidences without counting correlated agents twice, an interval instead of a single
number, escalation to a person or a bigger model when confidence is low, and monitoring.

The benchmark in this repository showed that reported confidence is inflated and that agents' errors are correlated;
this module applies both findings when agents actually talk to each other.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"
SCHEMA_VERSION = "1.0"


@dataclass
class Claim:
    """What one agent says about one answer, ready to travel in an MCP tool result or an A2A message."""

    agent: str
    answer: str
    confidence: float  # as the agent reported it, 0..1
    calibrated: Optional[float] = None  # after calibration on the agent's history
    low: Optional[float] = None
    high: Optional[float] = None
    evidence: List[str] = field(default_factory=list)  # sources or ids that support the answer
    basis: str = "self-report"  # self-report | sampled-agreement | verifier | logprob

    def to_json(self) -> str:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return json.dumps({"uncertainty_wire": SCHEMA_VERSION, **asdict(self)}, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Claim":
        d = json.loads(text)
        if d.pop("uncertainty_wire", None) is None:
            raise ValueError("not an uncertainty-wire message")
        return cls(**d)


JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Uncertainty wire claim",
    "type": "object",
    "required": ["uncertainty_wire", "agent", "answer", "confidence"],
    "properties": {
        "uncertainty_wire": {"const": SCHEMA_VERSION},
        "agent": {"type": "string"},
        "answer": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "calibrated": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "low": {"type": ["number", "null"]},
        "high": {"type": ["number", "null"]},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "basis": {"enum": ["self-report", "sampled-agreement", "verifier", "logprob"]},
    },
}


def to_mcp_content(claim: Claim) -> dict:
    """An MCP tool-result content block carrying the claim (text for people, structured for agents)."""
    return {"type": "text", "text": claim.answer, "annotations": {"uncertainty_wire": json.loads(claim.to_json())}}


def to_a2a_part(claim: Claim) -> dict:
    """An A2A message part (a data part) carrying the claim."""
    return {"kind": "data", "data": json.loads(claim.to_json()), "metadata": {"schema": "uncertainty-wire/1.0"}}


# --------------------------------------------------------------------------- calibration


def _logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class Calibrator:
    """Platt scaling (a, b on the logit) fitted to an agent's past (confidence, was it right) pairs, with the number
    of examples so callers can see how much to trust it."""

    a: float = 1.0
    b: float = 0.0
    n: int = 0

    def __call__(self, p: float) -> float:
        return _sig(self.a * _logit(p) + self.b)

    @classmethod
    def fit(cls, history: Sequence[Tuple[float, int]], iters: int = 500, lr: float = 0.1, l2: float = 0.01):
        if len(history) < 10:
            return cls(n=len(history))  # too little to learn from: leave the confidence as reported
        a, b = 1.0, 0.0
        xs = [_logit(p) for p, _ in history]
        ys = [int(y) for _, y in history]
        n = len(xs)
        for _ in range(iters):
            ga = gb = 0.0
            for x, y in zip(xs, ys):
                e = _sig(a * x + b) - y
                ga += e * x
                gb += e
            a -= lr * (ga / n + l2 * (a - 1))
            b -= lr * (gb / n)
        return cls(round(a, 4), round(b, 4), n)


def interval(p: float, n_effective: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson interval for a probability estimated from about `n_effective` comparable past cases."""
    if n_effective <= 0:
        return 0.0, 1.0
    d = 1 + z * z / n_effective
    centre = (p + z * z / (2 * n_effective)) / d
    half = z * math.sqrt(p * (1 - p) / n_effective + z * z / (4 * n_effective ** 2)) / d
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def ece(pairs: Sequence[Tuple[float, int]], bins: int = 10) -> float:
    if not pairs:
        return 0.0
    tot = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        g = [(p, y) for p, y in pairs if lo <= p < hi or (i == bins - 1 and p == 1.0)]
        if g:
            tot += len(g) * abs(sum(p for p, _ in g) / len(g) - sum(y for _, y in g) / len(g))
    return round(tot / len(pairs), 4)


def reliability(pairs: Sequence[Tuple[float, int]], bins: int = 10) -> List[Tuple[float, float, int]]:
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        g = [(p, y) for p, y in pairs if lo <= p < hi or (i == bins - 1 and p == 1.0)]
        if g:
            out.append((round(sum(p for p, _ in g) / len(g), 3), round(sum(y for _, y in g) / len(g), 3), len(g)))
    return out


# --------------------------------------------------------------------------- combining agents


def error_correlation(history: Dict[str, Sequence[int]]) -> float:
    """Average pairwise correlation of agents' errors (1 = wrong together), from aligned right/wrong histories."""
    names = list(history)
    vals = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = [1 - x for x in history[names[i]]]
            b = [1 - x for x in history[names[j]]]
            n = min(len(a), len(b))
            if n < 3:
                continue
            a, b = a[:n], b[:n]
            ma, mb = sum(a) / n, sum(b) / n
            va = sum((x - ma) ** 2 for x in a)
            vb = sum((x - mb) ** 2 for x in b)
            if va and vb:
                vals.append(sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb))
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def combine(claims: Sequence[Claim], rho: float = 0.0, prior: float = 0.5) -> Dict[str, object]:
    """Combine claims about the same question. Agreeing agents add log-odds, but each extra agent counts only
    1/(1 + (n-1)·rho) as much when their errors are correlated (rho = error_correlation), so three agents that copy
    each other do not look three times as sure. Disagreeing answers are compared as alternatives."""
    if not claims:
        return {"answer": None, "p": 0.0, "agents": 0}
    by: Dict[str, List[Claim]] = {}
    for c in claims:
        by.setdefault(c.answer.strip().lower(), []).append(c)
    n = len(claims)
    weight = 1.0 / (1.0 + (n - 1) * max(0.0, min(1.0, rho)))
    scores = {}
    for ans, cs in by.items():
        s = _logit(prior)
        for c in cs:
            p = c.calibrated if c.calibrated is not None else c.confidence
            s += weight * (_logit(p) - _logit(prior))
        scores[ans] = s
    # turn the alternatives' scores into probabilities that sum to one
    m = max(scores.values())
    ex = {a: math.exp(s - m) for a, s in scores.items()}
    if len(ex) == 1:
        a = next(iter(ex))
        return {"answer": by[a][0].answer, "p": round(_sig(scores[a]), 4), "agents": n,
                "effective_agents": round(n * weight, 2), "alternatives": {}}
    z = sum(ex.values())
    best = max(ex, key=ex.get)
    return {"answer": by[best][0].answer, "p": round(ex[best] / z, 4), "agents": n,
            "effective_agents": round(n * weight, 2),
            "alternatives": {by[a][0].answer: round(v / z, 4) for a, v in ex.items() if a != best}}


def decide(p: float, act_at: float = 0.85, escalate_at: float = 0.6) -> str:
    """act (go ahead), ask_bigger_model (retry with a stronger model), or ask_person."""
    if p >= act_at:
        return "act"
    if p >= escalate_at:
        return "ask_bigger_model"
    return "ask_person"


def sampled_agreement(answers: Sequence[str]) -> Tuple[str, float]:
    """Confidence from asking the same model several times: the share of samples that gave the top answer. Usually
    better calibrated than a model's stated confidence."""
    if not answers:
        return "", 0.0
    counts: Dict[str, int] = {}
    for a in answers:
        k = a.strip().lower()
        counts[k] = counts.get(k, 0) + 1
    best = max(counts, key=counts.get)
    first = next(a for a in answers if a.strip().lower() == best)
    return first, round(counts[best] / len(answers), 4)


# --------------------------------------------------------------------------- monitoring


def drift(old: Sequence[Tuple[float, int]], new: Sequence[Tuple[float, int]], tolerance: float = 0.05) -> Dict:
    """Has an agent's calibration got worse? Compares ECE and the gap between stated confidence and accuracy."""
    def gap(pairs):
        return (sum(p for p, _ in pairs) / len(pairs) - sum(y for _, y in pairs) / len(pairs)) if pairs else 0.0
    e_old, e_new = ece(old), ece(new)
    return {"ece_before": e_old, "ece_now": e_new, "overconfidence_now": round(gap(new), 4),
            "alert": e_new > e_old + tolerance}


def reliability_svg(series: Dict[str, Sequence[Tuple[float, int]]], size: int = 340) -> str:
    cols = [BLUE, YELLOW, GREEN, RED, "#123A6E", "#B58800", "#3B7F3B", "#931B1B"]
    pad, s = 40, size - 70
    parts = [f'<rect x="{pad}" y="{pad}" width="{s}" height="{s}" fill="none" stroke="#333"/>',
             f'<line x1="{pad}" y1="{pad + s}" x2="{pad + s}" y2="{pad}" stroke="#999" stroke-dasharray="4"/>']
    for i, (name, pairs) in enumerate(series.items()):
        pts = " ".join(f"{pad + p * s:.1f},{pad + s - o * s:.1f}" for p, o, _ in reliability(pairs))
        col = cols[i % len(cols)]
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<text x="{pad + 6}" y="{pad + 16 + 14 * i}" font-size="11" fill="{col}">{name}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" font-family="sans-serif">'
            f'<text x="{pad}" y="24" font-size="12">Stated confidence (x) against accuracy (y)</text>{"".join(parts)}'
            f'</svg>')


def dashboard(history: Dict[str, Sequence[Tuple[float, int]]]) -> str:
    rows = "".join(
        f"<tr><td>{a}</td><td>{len(h)}</td><td>{sum(p for p, _ in h) / len(h):.2f}</td>"
        f"<td>{sum(y for _, y in h) / len(h):.2f}</td><td>{ece(h)}</td></tr>"
        for a, h in history.items() if h)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Agent confidence</title></head><body style='"
            "font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto'><h1>Agent confidence</h1>"
            "<table border='0' cellpadding='6'><tr><th>Agent</th><th>Answers</th><th>Mean confidence</th>"
            f"<th>Accuracy</th><th>ECE</th></tr>{rows}</table>{reliability_svg(history)}</body></html>")
