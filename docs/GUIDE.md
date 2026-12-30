# Which method, when

| Situation | Use | Why |
|---|---|---|
| An agent states its confidence | `Calibrator.fit` on its own history, then `interval` | Stated confidence is usually inflated (the benchmark's first finding); a few hundred past answers correct most of it |
| You can ask the same model several times | `sampled_agreement` | The share of samples that agree is usually better calibrated than a stated number |
| Several agents answer the same question | `combine` with `rho = error_correlation(...)` | Agents built on the same model make the same mistakes (the second finding); correlated agents should not count as independent votes |
| Deciding what to do with the answer | `decide` | Act when sure, retry with a stronger model in the middle, ask a person when unsure |
| Agents talk over MCP or A2A | `to_mcp_content`, `to_a2a_part`, `JSON_SCHEMA` | The claim, its calibrated value, its interval and its evidence travel together |
| Keeping it honest over time | `drift` and the dashboard | An agent's calibration can slip after a model or prompt change |
