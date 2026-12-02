# GNN v2 and portfolio backtest: pre-registration (written 2026-12-02, before pulling new data or running)

Same universe, months and graphs as the network momentum study (reports/network_momentum_preregistration.md):
US common stocks, price >= $5, cap > NYSE 10th percentile, formation months 2005-01 to 2025-11, test years
2010-2025 with an expanding training window. Everything uses information available at the end of month t.

## New data (one WRDS pull)
- CRSP monthly v2 volume and shares outstanding (turnover).
- Compustat quarterly book equity (ceqq) linked by the CRSP/Compustat link table. Point in time: a quarter is
  usable from the month after its report date (rdq), or 4 months after the fiscal quarter end if rdq is missing.
- Fama-French monthly factors (market, size, value, profitability, investment, momentum, risk-free rate).
- Monthly returns of SPY and IEF (for SPY and 60/40 benchmarks).

## Node features (winsorized 1/99% and z-scored each month)
Last-month return; momentum over months t-11..t-1, t-5..t-1 and t-2..t; 12-month return volatility; log market
cap; 3-month average turnover; log book-to-market. Missing values set to 0 after z-scoring, plus a missing flag
for book-to-market.

## Relations (typed and directed; rebuilt monthly, point in time)
learned (10 most correlated over 36 months), industry (same 3-digit SIC, mean aggregation), customers of the
stock, suppliers of the stock, competitors (from Revere CUSTOMER/SUPPLIER/COMPETITOR rows). Edge weight
1 + revenue_percent/10 where Revere reports a revenue share, else 1.

## Models (same features, same splits)
- GNN v2: node encoder (MLP to 32), two relational graph-attention layers (attention over neighbors within each
  relation, industry by mean), then attention across relations per stock, then an output head. PyTorch.
- MLP: the same network with every relation removed (isolates the value of the graph).
- Linear: ridge regression on the node features plus each relation's neighbor-average of every feature.
- Reference: GNN v1 results from nm_gnn.py, and plain 12-2 momentum.
Training: loss = minus the monthly correlation between predictions and rank-transformed next-month returns
(an IC loss). Adam, learning rate 1e-3, at most 60 epochs, epochs picked on the last training year, average of
5 seeds. No other architecture or hyperparameter search.

## Primary criteria (monthly out-of-sample rank IC, Diebold-Mariano with Newey-West 6 lags, 2010-2025)
- P1: GNN v2 beats the linear model, t > 2.
- P2: GNN v2 beats the MLP without graph, t > 2 (the graph adds value).

## Portfolios (fixed now)
- Long-short: top minus bottom decile of each model's prediction, equal-weighted, held 3 months (overlapping,
  one third rebalanced monthly), 10 bp per side on measured turnover. Success: net Fama-French 5-factor +
  momentum alpha with t > 2.
- Long-only (descriptive, like last semester's deck): top decile, equal-weighted, held 3 months, net of costs,
  vs SPY, the equal-weighted universe and 60/40 (SPY/IEF, rebalanced monthly). Reported: total and annual
  return, volatility, Sharpe (excess of the risk-free rate), max drawdown, Calmar, and returns by market period:
  2010-2014, 2015-2019, COVID crash (2020-02 to 2020-03), COVID recovery (2020-04 to 2020-12), 2021,
  2022 rate hikes, 2023-2025.
Benchmarks for the long-short: plain 12-2 momentum deciles and the linear model's deciles, same rules.

## Implementation notes (2026-12-02, before the walk-forward run)
- PyTorch 2.15 in a separate Python 3.12 environment (no PyTorch build exists for Python 3.14), CPU.
- For speed, the validation run that picks the number of epochs stops after 10 epochs without improvement
  (still capped at 60). The 16 test years run in parallel processes; each year's training is unchanged.
