# alpha-mining-agent

LLM + evolutionary closed-loop **cross-sectional alpha factor mining**, built
around a small expression DSL and vectorized (pandas/numpy) operators, with
first-class **anti-overfitting guardrails**. Runs fully offline on synthetic
data and upgrades to **Qlib** data and a real **LLM** mutator when available.

## Closed loop

```
Context   data.load_dataset + operators        panel (date x symbol) + operator library
Generate  agent.seed / agent.mutate            LLM or rule-based AST rewriter
Sandbox   expression.evaluate                  safe AST eval (raises EvalError)
Evaluate  evaluator.evaluate                   RankIC / ICIR / LS-Sharpe + guardrails
Feedback  search loop                          error traceback OR metrics -> agent
```

Guardrails baked into evaluation:
- IS / OOS split and **IS→OOS RankIC decay** flag
- **Walk-forward** (rolling) RankIC for stability
- **Incremental IC** vs the accepted factor pool (orthogonality / novelty gate)
- **Deflated Sharpe Ratio** accounting for the number of trials

## Install

```bash
# with uv (recommended)
uv venv --python 3.11
uv pip install -e ".[dev]"          # add ",llm" and/or ",qlib" as needed
```

## Run

```bash
# offline: synthetic data + rule-based agent
alpha-mine --source synthetic --generations 8 --population 12 -v

# JSON output (for pipelines)
alpha-mine --source synthetic --json > result.json

# real LLM mutation (OpenAI-compatible)
export OPENAI_API_KEY=sk-...
alpha-mine --backend llm -v

# real A-share data via Qlib (after `qlib` install + data bundle)
alpha-mine --source qlib -v
```

## Project layout

```
src/alpha_agent/
  operators/        vectorized operator library + registry (single source of truth)
  expression.py     S-expression AST + safe evaluator (the sandbox)
  data.py           synthetic + Qlib dataset loaders -> wide DataFrames
  evaluator.py      RankIC/ICIR/Sharpe + IS/OOS, walk-forward, incremental IC, DSR
  agent.py          RuleAgent (offline) + LLMAgent (OpenAI) with fallback
  search.py         evolutionary loop (elitism, crossover, novelty acceptance)
  cli.py            `alpha-mine` entry point
tests/              pytest suite (operators, evaluator, agent, search)
configs/            example run configs
scripts/            Qlib data bootstrap helper
```

## Factor DSL

Factors are JSON S-expressions the agent mutates, e.g. a momentum/volume
divergence factor:

```json
["neg",
 ["ts_corr",
  ["cs_rank", ["ts_delta", ["log", ["field", "volume"]], 2]],
  ["cs_rank", ["div", ["sub", ["field", "close"], ["field", "open"]],
                      ["field", "open"]]],
  6]]
```

Operators are declared once in `operators/registry.py`; adding one there makes
it available to the evaluator and the agent simultaneously.

## Market regime / timing layer

`regime.py` adds a second, orthogonal layer on top of the cross-sectional
search: whole-market `date -> scalar` indicators (derivatives sentiment,
liquidity, breadth) for position gating and for *conditioning* factor
evaluation by market state.

- `compute_indicators(ds)` derives turnover, breadth, advance/decline,
  realized vol and dispersion from the price panel (offline-runnable).
- `load_external_indicators(...)` is the wiring point for real feeds
  (IH/IF basis, option PCR, iVX, margin-buy ratio, main-capital inflow).
- `label_regime(...)` classifies each day into risk_on / neutral / risk_off
  using **adaptive quantile thresholds** (not hard-coded magic numbers).
- `evaluate_by_regime(factor, ds)` reports RankIC within each regime, a
  state-based complement to walk-forward validation.

New breadth-style operators (in `operators/library.py`):
- `cs_breadth(x)` : per-date positive fraction, broadcast across symbols.
- `ts_consecutive(x)` : per-symbol run length of consecutive positive values
  (models "consecutive limit-up boards").

Note: dashboard thresholds such as "turnover > 1.2T" or "blow-up rate > 40%"
are treated as **continuous variables**, never hard-coded, to avoid
overfitting and regime drift.
## Deployment notes (Linux)

- Pin Python 3.10–3.12 (Qlib lacks 3.13 wheels at time of writing).
- `pip install -e ".[qlib]"` then bootstrap data:
  `python scripts/get_qlib_data.py` (wraps `qlib.run.get_data`).
- The search is CPU-bound and embarrassingly parallel across candidates; a
  process pool over `EvolutionarySearch._evaluate_one` is the natural scale-out.

## Roadmap / known gaps

- Vectorize `ts_argmax`/`ts_rank`/`ts_corr` (currently `rolling().apply`).
- Residual-orthogonalized incremental IC (regress exposure on the pool).
- Transaction cost / turnover model; suspension & price-limit handling.
- BH-FDR control across the full generated factor set.

## License

MIT