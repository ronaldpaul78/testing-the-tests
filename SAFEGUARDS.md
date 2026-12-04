# Safeguards and the modules that implement them

Generated from `paper/mutations/catalogue.json` by `paper/scripts/build_replication_package.py`
(Table 1 of the paper reports the mutation-testing results for each safeguard).

| Safeguard | Modules |
|---|---|
| Ablation correctness | `gold_quant_bot/paper/ablation.py`, `gold_quant_bot/paper/leaky.py` |
| Acceptance criteria | `gold_quant_bot/experiments/criteria.py` |
| Conservative fills | `gold_quant_bot/backtest/engine.py`, `gold_quant_bot/models/labeling.py` |
| Data forensics | `gold_quant_bot/data/mt5_history.py` |
| Forward-only HMM | `gold_quant_bot/models/meta_model.py`, `gold_quant_bot/models/regime.py` |
| Next-open execution | `gold_quant_bot/backtest/engine.py`, `gold_quant_bot/backtest/portfolio.py`, `gold_quant_bot/backtest/positions.py`, `gold_quant_bot/models/labeling.py` |
| Noise-floor statistics | `gold_quant_bot/paper/noise_floor.py`, `paper/scripts/run_ablation_noise.py` |
| One open position | `gold_quant_bot/backtest/engine.py` |
| Purged validation | `gold_quant_bot/models/cv.py`, `gold_quant_bot/models/meta_model.py` |
| Realistic costs | `gold_quant_bot/backtest/engine.py`, `gold_quant_bot/backtest/portfolio.py`, `gold_quant_bot/backtest/positions.py` |
| Risk controls | `gold_quant_bot/execution/risk_manager.py` |
| Sealed hold-out | `gold_quant_bot/experiments/holdout.py` |
| Signal specification | `gold_quant_bot/strategies/tsmom.py` |
| Tax asymmetry | `gold_quant_bot/backtest/portfolio.py` |
| Time-zone sessions | `gold_quant_bot/backtest/engine.py`, `gold_quant_bot/execution/risk_manager.py`, `gold_quant_bot/features/sessions.py` |
| Trial registry and DSR | `gold_quant_bot/backtest/metrics.py`, `gold_quant_bot/experiments/criteria.py`, `gold_quant_bot/experiments/run.py`, `gold_quant_bot/paper/ablation.py` |
| Truncation invariance | `gold_quant_bot/backtest/engine.py`, `gold_quant_bot/data/synchronizer.py`, `gold_quant_bot/data/total_return.py`, `gold_quant_bot/experiments/run.py`, `gold_quant_bot/features/kalman.py`, `gold_quant_bot/features/pipeline.py`, `gold_quant_bot/features/volatility.py`, `gold_quant_bot/models/events.py`, `gold_quant_bot/models/regime.py`, `gold_quant_bot/strategies/tsmom.py` |
