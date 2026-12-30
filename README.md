# Agent Uncertainty Wire: how AI agents report and combine confidence

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24228563.svg)](https://doi.org/10.5281/zenodo.24228563)
[![tests](https://github.com/MHKhan50/agent-uncertainty-wire/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/agent-uncertainty-wire/actions/workflows/tests.yml)

**Version:** 0.3.0 · **Author:** Muzammal Hussain · **Date:** 23 October 2026  
**Runtime:** Python 3.9+; standard library only. The synthetic benchmark needs no internet or LLM; the real-model experiment needs Ollama.

## Using it between real agents

`src/wire.py` and `wire_cli.py` apply the benchmark's two findings (inflated confidence, correlated errors) when
agents actually exchange answers; the experiments and their results are unchanged.

```bash
python wire_cli.py calibrate history.csv          # agent,confidence,correct -> out/calibrators.json + dashboard
python wire_cli.py combine claims.json --calibrators out/calibrators.json   # one answer, probability, decision
python wire_cli.py schema                          # JSON Schema of the claim message
```

| Part | What it does |
|---|---|
| Claim message | agent, answer, stated and calibrated confidence, interval, evidence, basis; carried in MCP content or an A2A data part |
| Calibration | Platt scaling on each agent's own history; left as stated when there are fewer than 10 past answers |
| Interval | a Wilson interval from how many comparable past answers there are |
| Combining | log-odds pooling where each extra agent counts 1/(1 + (n-1)·rho), rho measured from the agents' errors |
| Decision | act, retry with a stronger model, or ask a person |
| Sampled agreement | confidence from repeated sampling, an alternative to stated confidence |
| Monitoring | calibration drift alerts, reliability chart, dashboard |

Guides: [which method, when](docs/GUIDE.md) and [Roman Urdu](docs/urdu.md). A `Dockerfile` runs the commands.

## Easy start (no terminal needed)

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it, or clone it.
2. On a Mac, double-click **`start.command`** (the first time, right-click → Open, because it was downloaded).
   On Windows or Linux, run `python ui.py`.
3. A page opens in your browser. Press **Run** to repeat the whole study; its tables and charts appear on the
   page. It runs in a fresh copy, so the published `outputs/` are never changed.

## Research question

In a controlled binary-decision task with heterogeneous agents, how do simple confidence aggregation rules compare with label-only voting, and how does a separate calibration split affect team-level probabilities when reported confidence is inflated?

This is a **synthetic benchmark**, not an evaluation of real LLMs or proof that a real agent system is safe.

## Run

```bash
python3 run_all.py
python3 -m unittest discover -s tests -v
```

No `pip install` is needed. The run regenerates:

- `data/agent_messages.csv`: synthetic agent messages, calibration/test split and two confidence regimes.
- `outputs/predictions.csv`: held-out predictions for all five policies.
- `outputs/seed_summary.csv`: metrics per seed, regime and policy.
- `outputs/metrics_summary.csv`: means and between-seed standard deviations.
- `outputs/paired_policy_differences.csv`: paired differences across seeds with descriptive t intervals.
- `outputs/agent_calibration_diagnostics.csv` and `outputs/agent_reliability_bins.csv`: held-out agent-level calibration diagnostics.
- `outputs/accuracy.svg`, `outputs/brier_score.svg`, `outputs/ece.svg`: team-level metric charts.
- `outputs/agent_reliability_calibrated.svg`, `outputs/agent_reliability_overconfident.svg`: agent reliability diagrams by regime.

## Experimental design

- Five seeds; 2,500 scenarios per seed.
- Three simulated agents with different nominal skills.
- 40% of scenarios per seed reserved for calibration; 60% held out.
- Each base scenario's truth and agent predictions are paired across `calibrated` and `overconfident` confidence regimes. The latter adds 0.18 to reported confidence before clipping.
- The per-agent logistic calibrator maps reported confidence to the probability that an agent's label is correct, fitted only on calibration rows for that seed/regime/agent.

### Policies

- `label_only_majority`: average the binary labels as a soft-voting baseline, then threshold at 0.5.
- `confidence_weighted_raw`: average class probabilities implied by raw confidence.
- `confidence_weighted_calibrated`: average class probabilities implied by calibrated correctness probabilities.
- `independent_log_odds_raw`: combine signed log-odds of raw agent correctness probabilities.
- `independent_log_odds_calibrated`: combine signed log-odds of calibrated agent correctness probabilities.

The independent-log-odds rules assume a balanced class prior and conditionally independent agent errors. This assumption can fail when agents share models, prompts, data, tools or failure modes. It is a comparison baseline, not a universally correct aggregator.

## Metrics

- **Accuracy:** proportion of team labels matching synthetic truth; higher is better.
- **Brier score:** mean squared error of the predicted probability for class 1; lower is better.
- **Expected calibration error (ECE):** ten-bin, confidence-weighted gap between predicted confidence and empirical accuracy; lower is better. ECE depends on binning and is not a complete calibration diagnosis.

The paired intervals in `paired_policy_differences.csv` use differences between seed-level metrics. There are only five default seeds, so these intervals are descriptive and should not be treated as definitive population-level inference.

## Limitations and interpretation

1. Rows are generated by code, not collected from people, real software agents or a public benchmark.
2. `generator_accuracy_probability` is simulator oracle metadata and would not be available at inference time in a real system.
3. The logistic calibrator can fail under distribution shift, changing reliability, small calibration samples or correlated errors. Better agent-level calibration does not guarantee better team-level probabilities.
4. Three simulated agents and binary labels do not represent tool-using LLMs or long-horizon planning.
5. Rankings depend on simulator assumptions; do not call these results real-world validation, a safety guarantee or proof that confidence-aware communication always helps.

## Experiments in this repository

| Folder | What it tests | Agents |
|---|---|---|
| `src/`, `run_all.py` | Five rules for combining three agents' confidence | simulated |
| `experiments/confidence_inflation/` | A one-number correction for overconfident agents | simulated |
| `experiments/correlated_errors/` | Majority voting when agents fail together | simulated |
| `experiments/real_llm_confidence/` | Real verbal confidence of qwen2.5:3b and llama3.1:8b on clinic notes in English and Roman Urdu, error overlap and the same five rules | local LLMs (Ollama) |

Write-ups: [Averaging agents' confidence made the team less trustworthy](https://masmatixinnovations.co.uk/insights/agent-uncertainty-wire.html), [A one-number fix for overconfident agents worked, but barely](https://masmatixinnovations.co.uk/insights/confidence-inflation-calibration.html), [When AI agents fail together, more votes do not help](https://masmatixinnovations.co.uk/insights/correlated-errors-multi-agent-decisions.html), [Three local AI models mixed up left and right in Roman Urdu, and were sure they were right](https://masmatixinnovations.co.uk/insights/roman-urdu-left-right-confidence.html).

![Accuracy by aggregation method](outputs/accuracy.svg)

![Expected calibration error](outputs/ece.svg)

![Reliability diagram, overconfident agents](outputs/agent_reliability_overconfident.svg)

## Reuse

Code: MIT (`LICENSE`). Generated data and results: CC BY 4.0 (`DATA_LICENSE.txt`). DOI: [10.5281/zenodo.24228563](https://doi.org/10.5281/zenodo.24228563).

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
