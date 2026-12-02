# Do Earnings Surprises Spread Through the Supply Chain?

UMass Quant, Fall 2026. Graph-based return prediction with CRSP, Compustat, FactSet Revere and OptionMetrics.

## Abstract

We set out to test whether one company's earnings news predicts the stock returns of its suppliers, customers
and competitors, extending Cohen & Frazzini (2008), "Economic Links and Predictable Returns", to the AI-era
semiconductor supply chain, and then to model that spread with a graph neural network (GNN).

The earnings version of the idea does not hold up. A borderline signal in 15 chip stocks disappeared when we
expanded to 39 firms, compared linked firms fairly with similar unlinked firms, used a better surprise measure,
and repeated the test in healthcare. Partners react to earnings news at the same moment as everyone else in the
sector, so nothing is left to trade afterwards.

The monthly version does hold up. Across about 2,200 US stocks a month from 2005 to 2025, a stock's next-month
return follows last month's returns of its industry peers (t = 3.76) and of its real supply-chain partners
(t = 3.19), and supply-chain links add information beyond both industry and price-similarity graphs (t = 2.48,
beats all 200 placebo graphs). The effect is concentrated in smaller stocks, has weakened since 2015, and is
roughly breakeven after trading costs in recent years.

The final GNN, a relational graph attention network over five link types with richer stock features and a ranking
loss, more than doubles the out-of-sample rank IC of our first, simpler GNN (0.035, t = 4.85) and beats a linear model on the
same features (t = 2.68). It does not beat the same network without the graph (t = 0.56), so most of the gain
comes from the features. Its top-decile long-only portfolio beats the equal-weighted universe (Sharpe 0.70 vs
0.60, smaller drawdown) but trails SPY in a large-cap decade, and its return is explained by market and size
exposure; the market-neutral version's factor-adjusted alpha (t = 1.55) misses our pre-registered bar.

## Results at a glance

| Question | Answer | Key number |
|---|---|---|
| Do partners drift after a company's earnings? (15 chip stocks) | Borderline yes | slope 0.078, t 1.94, beats 96.6% of random graphs |
| Does it survive 39 firms and a fair comparison? | No | slope -0.014, t -0.81, beats 21.8% of random graphs |
| Does it hold in healthcare (pre-registered)? | No | slope 0.020, t 0.60, beats 75.0% |
| Is there a 1-2 day lag to trade? | No | partners move the same 2 days (t 10.6), nothing on day 1 |
| Do partners' returns predict next month's return? (2,200 stocks/month) | Yes | industry t 3.76, supply chain t 3.19 |
| Do supply-chain links add beyond industry and price graphs? | Yes | t 2.48, beats 100% of 200 placebo graphs |
| Is it tradeable after costs? | Barely, and not since 2015 | 0.56%/month gross, about 0.00% net in 2015-2025 |
| Does holding 3 months fix the costs? (pre-registered) | Helps, not significant | net Sharpe 0.25 to 0.39, net t 1.71 (needed > 2) |
| Does a first, simple GNN beat a linear model? | Not by our margin | GNN rank IC t 3.31; vs linear network model t 1.54 (needed > 2) |
| Does the final GNN beat a linear model on the same features? | Yes | rank IC 0.035 (t 4.85); vs linear t 2.68 |
| Does the graph add beyond the features? | No | GNN vs same network without graph: t 0.56 |
| Is the GNN portfolio profitable after costs? | Partly | long-only Sharpe 0.70 vs equal-weight 0.60 (SPY 0.92); long-short alpha t 1.55 |
| Does Revere date links before they were public? (NVIDIA check) | No sign of it | 10 of 12 start dates on or after NVIDIA's first 10-K mention |

"Beats random graphs" means the real graph's result is compared with the same test run on graphs where the
companies are randomly relabeled. A real effect should beat at least 95% of them.

## Hypothesis and inspiration

- **Cohen & Frazzini (2008).** Investors are slow to connect news about a customer to its suppliers, so
  customer returns predict supplier returns the following month, most strongly for small, less-followed firms.
- **Our first hypothesis.** After firm A reports earnings, the stocks of A's supply-chain partners drift in the
  direction of A's earnings reaction over the next 2 to 21 trading days, more than unlinked firms do. If so,
  a GNN over the supply-chain graph should predict that drift.
- **Pu, Roberts, Dong & Zohren (2023), "Network Momentum across Asset Classes."** Graphs learned from price
  data give momentum spillovers that work out of sample. This motivated the second half of the project.

## Data

All data comes from WRDS under the UMass license. **No WRDS data is included in this repository**; the scripts
pull it into local `data*/` folders, which are gitignored.

| Dataset | WRDS library | Used for |
|---|---|---|
| CRSP daily and monthly (v2) | `crsp.dsf_v2`, `crsp.msf_v2` | Returns, prices, market cap, SIC codes, SPY benchmark (PERMNO 84398) |
| Compustat quarterly | `comp.fundq` | Earnings report dates (`rdq`), sales, EPS, split factors |
| CRSP/Compustat link | `crsp.ccmxpf_linktable` | PERMNO to GVKEY, with link dates |
| FactSet Revere Supply Chain | `factset_revere_supply_chain` | Dated customer, supplier and competitor links since 2003 |
| OptionMetrics | `optionm.vsurfd*` | 30-day implied volatility, options-implied earnings moves |

We have no analyst consensus data (IBES is sample-only on our subscription). A year-over-year EPS surprise
barely related to how stocks reacted (rank correlation 0.05 to 0.09), so the earnings surprise is measured as
the reporting stock's own 2-day return relative to SPY.

## How the project developed

### 1. First pass: 15 semiconductor stocks

NVDA, AMD, INTC, TSM, AVGO, QCOM, MU, AMAT, LRCX, KLAC, ASML, MRVL, TXN, ADI, GFS, 2018-2025, 570 earnings
announcements. Supply-chain links come from FactSet Revere (72 supplier-customer pairs), checked by hand
(for example TSMC supplies NVIDIA, with NVIDIA at 17% to 20% of TSMC's revenue in early years).

- Most firms report after the close: the reporter's average absolute move is 4.7% on day +1 vs 2.0% on day 0,
  so the surprise window is days 0 to 1.
- Over days 2 to 21, linked firms outperformed unlinked semis by about 0.8% per 10% move in the reporter
  (slope 0.078, t 1.94), beating 96.6% of 500 random graphs. Borderline, but enough to keep going.

### 2. Bigger universe, stricter tests: the effect disappears

We added 9 data-center customers (MSFT, AMZN, GOOGL, META, AAPL, ORCL, CSCO, DELL, SMCI) and 15 smaller
suppliers in packaging, materials, test and equipment (AMKR, ASX, ENTG, TER, FORM, ONTO, COHU, KLIC, MKSI,
UCTT, ICHR, ACLS, CAMT, AEHR, PLAB): 39 firms, 1,514 announcements, 319 supplier-customer links.

| Test (days 2-21, linked minus unlinked) | Slope (t) | Beats random graphs |
|---|---|---|
| 15 chip firms, all links (first pass) | 0.078 (1.94) | 96.6% |
| 39 firms, all links | 0.004 (0.22) | 53.2% |
| 39 firms, same-group comparison | -0.014 (-0.81) | 21.8% |
| Chip-to-chip links only, same-group | 0.078 (1.94) | 96.8% |
| Chip news to customers, same-group | 0.088 (1.43) | 87.6% |
| Small suppliers and chips, same-group | t -0.94 to -1.16 | 12% to 15% |

![Share of random graphs the real graph beats, for each earnings-propagation test](reports/figures/earnings_placebo.png)

The "same-group" comparison matters: chip earnings move all of big tech, linked or not. Comparing linked
customers only with unlinked customers (and chips with chips) removes that group co-movement, and the
customer effect goes with it. Small suppliers, where Cohen & Frazzini found the strongest effect, show nothing.

A walk-forward model (trained on past years only, tested 2019-2025) gained nothing from link terms
(out-of-sample R² 1.17% with links vs 1.23% without). Following the reporter's reaction lost money for linked
and unlinked firms alike (Sharpe about -0.9), because chip stocks that fall with a reporter tend to bounce back
the following week.

### 3. Better surprise, shorter horizon, another industry

- **Options-scaled surprise.** We divided the 2-day move by the move the options market priced in beforehand
  (OptionMetrics term structure; median 6.6% for chips and big tech, 8.8% for small suppliers). A cleaner
  surprise should strengthen a real effect. It got weaker (all links: beats 59.4% of random graphs).
- **Day 1-2 lag.** Partners move strongly during the same 2 days as the reporter (t 10.6), but linked firms
  move no more than unlinked ones, and there is nothing left on day 1 (t -0.75) or day 2.
- **Healthcare replication.** 44 firms in pharma, devices, services and suppliers, with the test written down
  before any data was pulled. Primary test: slope 0.020, t 0.60, beats 75.0% of random graphs. Not met.

### 4. Other graph ideas (all null, each specified before running)

| Idea | Result |
|---|---|
| Early reporters' news predicts a later partner's own earnings reaction (Thomas & Zhang 2008) | t -0.72, beats 19.8% |
| Monthly network momentum on the 39 firms | t 0.72, long-short Sharpe -0.29 |
| Partners' big moves predict bigger-than-priced moves (volatility spillover) | t -0.25, beats 34.0% |
| Volatility forecasting with graphs | market volatility helps (R² 21.0% to 28.7%); no graph adds beyond it |
| GNN for volatility (numpy, gradient-checked) | 29.7% vs 28.7% linear (not significant); a random graph does as well |

One side finding: a stock's own recent volatility improves on the options market's forecast of next-week
volatility (R² 35.3% to 37.9%, t -4.11).

**Why the earnings idea failed.** These are among the most-watched stocks in the world, and links like
TSMC to NVIDIA are public knowledge. The slow-to-notice mechanism behind Cohen & Frazzini needs investors to
miss a link; on earnings day everyone is looking, so partners are repriced within minutes.

### 5. The pivot: network momentum across the US market

The lesson from the earnings tests was that slow information flow, if it exists, lives in smaller,
less-followed stocks and builds up over weeks rather than on one announcement day. So we moved to a monthly
horizon and a broad universe, and pre-registered the design
([reports/network_momentum_preregistration.md](reports/network_momentum_preregistration.md)).

**Setup**
- US common stocks on NYSE/AMEX/Nasdaq from CRSP monthly v2 (delisting returns included), price at least $5
  and market cap above the NYSE 10th percentile: median 2,211 stocks a month, 251 months (2005-01 to 2025-11).
- Three graphs rebuilt every month from information available at that month's end:
  - **Learned:** each stock's 10 most correlated stocks over the past 36 months.
  - **Industry:** stocks in the same 3-digit SIC code.
  - **Economic:** FactSet Revere customer, supplier and competitor links active that month, matched to CRSP by
    CUSIP (73% of stock-months have at least one link; median 7).
- Signal for each graph: the average of the neighbors' returns this month. Controls: the stock's own
  last-month return, 12-2 month momentum and size.

**Does it predict next month's return?** Fama-MacBeth regressions, Newey-West t-stats, signals standardized
each month.

| Signal | Next-month return per 1 SD | t | Beats random graphs |
|---|---|---|---|
| Industry | +0.22% | 3.76 | 100% |
| Economic (Revere) | +0.16% | 3.19 | 100% |
| Learned (correlation) | +0.06% | 1.00 | 100% |
| **Economic, controlling for industry and learned** | **+0.10%** | **2.48** | **100%** |

![Fama-MacBeth t-statistics for each graph signal](reports/figures/nm_tstats.png)

Both pre-registered criteria were met: the base effect replicates, and real supply-chain links carry
information beyond industry codes and price-similarity graphs.

**Where it lives and what it costs**
- No economic-link effect in large caps (t 0.34), consistent with the slow-attention explanation.
- Strong in 2005-2014 (t 3.21), weak in 2015-2025 (t 0.86).
- Top-minus-bottom decile portfolio on the economic signal: 0.56%/month before costs (t 2.55), but turnover is
  84% per month, so net returns are 0.39%, 0.22% and -0.12% per month at 5, 10 and 20 bp per trade. In
  2015-2025 the net return at 10 bp is 0.00%.
- **Lower-turnover test (pre-registered).** Holding each decile portfolio for 3 months (overlapping, one third
  rebalanced each month) cuts trading by about two thirds and raises the net Sharpe ratio from 0.25 to 0.39, but
  the net return is still not significant (0.25%/month, t 1.71; the bar was t > 2). A signal smoothed over
  3 months looks better (Sharpe 0.44, t 1.90) but was a secondary test, so we do not claim it.

![Net Sharpe ratios for monthly and lower-turnover versions](reports/figures/turnover.png)

**GNN vs linear models** (walk-forward, test years 2010-2025, trained only on earlier months)

The GNN is SIGN-style (Rossi et al. 2020): one- and two-hop neighbor averages over the three graphs feed a
small neural network with a linear skip connection, written in numpy.

| Model | Mean rank IC (t) | Long-short gross %/mo | Net Sharpe at 10 bp | Turnover |
|---|---|---|---|---|
| Own features only | 0.0116 (1.37) | -0.22 | -0.35 | 48% |
| Linear network model | 0.0093 (1.56) | 0.49 | 0.17 | 83% |
| Linear model, same inputs as GNN | 0.0133 (2.51) | 0.51 | 0.28 | 69% |
| **GNN** | **0.0151 (3.31)** | 0.49 | 0.25 | 69% |

![Mean monthly rank IC with 95% intervals for each model](reports/figures/gnn_ic.png)

The GNN has the best and most stable predictions (still t 2.75 in 2015-2025), but it beats the linear network
model with t 1.54, short of the pre-registered t > 2. A linear model given the same graph inputs does almost
as well (t 0.72 between them), so most of the gain comes from using more of the graph rather than from the
neural network itself.

![Cumulative long-short returns after costs for each model](reports/figures/gnn_cumulative.png)

After costs, a strategy using only each stock's own features loses 62% over 2010-2025, while the models with
graph inputs gain about 40%, mostly after 2020.

![Three-year rolling rank IC, GNN vs linear network model](reports/figures/gnn_rolling_ic.png)

### 6. Checking the data for look-ahead

FactSet Revere could leak information if it dated a relationship before it was public. We compared the first
Revere start date of 12 NVIDIA links with the first NVIDIA 10-K that names the partner (SEC EDGAR full-text
search). In 10 of 12 cases Revere's date is on or after the 10-K, often by months or years; the two earlier
dates (Amazon 2014, Oracle 2010) are consistent with Revere also reading press releases and partners' filings.
Details: [reports/nvda_revere_spotcheck.md](reports/nvda_revere_spotcheck.md).

### 7. The final GNN and a full portfolio backtest

Design, benchmarks and success bars were written down before running
([reports/gnn_v2_preregistration.md](reports/gnn_v2_preregistration.md)).

**Model.** Nine features per stock (last-month return, 3/6/12-month momentum, 12-month volatility, size,
turnover, book-to-market from Compustat used only after it was reported). Five link types: customers, suppliers
and competitors (FactSet Revere, weighted by revenue share where reported), price-similar stocks, and industry.
Two relational graph-attention layers (attention over neighbors within each link type, then over link types),
trained in PyTorch to maximize the monthly rank correlation with next-month returns, retrained every year
2010-2025, five seeds averaged. Benchmarks on the same splits: a linear model on the same features, the same
network without the graph (MLP), and 12-month momentum.

| Model (2010-2025) | Mean rank IC | t |
|---|---|---|
| **GNN** | **0.035** | **4.85** |
| MLP, no graph | 0.031 | 3.62 |
| Linear, same features | 0.025 | 3.48 |
| 12-month momentum | 0.010 | 1.18 |

Pre-registered tests: the GNN beats the linear model (t 2.68, met), but not the same network without the graph
(t 0.56, not met). It also beats 12-month momentum (t 2.80).

![Rank IC of the GNN and benchmarks](reports/figures/v2_ic.png)

**Portfolios** (decile portfolios held 3 months, 10 bp per trade, February 2010 to December 2025):

| Long-only | Ann. return | Volatility | Sharpe | Max DD | Calmar |
|---|---|---|---|---|---|
| GNN top decile | 12.4% | 16.8% | 0.70 | -25.7% | 0.48 |
| Equal-weight universe | 11.4% | 18.8% | 0.60 | -29.9% | 0.38 |
| SPY | 14.4% | 14.3% | 0.92 | -23.9% | 0.60 |
| 60/40 | 9.9% | 8.8% | 0.96 | -20.5% | 0.48 |

Where the long-only return comes from: a Fama-French regression explains 90% of it with market exposure (0.97)
and a tilt toward smaller stocks (0.46); the remaining alpha is about zero (-0.08%/month, t -0.61). The portfolio
holds about 230 stocks from every sector each month (only 2.6% semiconductors), so its return reflects the
2010-2025 market, not the chip stocks from the first phase. Stock-picking skill shows in the rank IC and the
long-short portfolio rather than in the long-only total.

The market-neutral long-short version earns 0.40%/month net and made money in the 2022 sell-off, but its
Fama-French 5-factor + momentum alpha (0.32%/month, t 1.55) misses the pre-registered t > 2.

A follow-up written down in advance tried to raise that alpha: the GNN retrained to predict factor- and
industry-adjusted returns, traded as an industry-neutral long-short with a buffer to cut trading. It still
predicts adjusted returns (rank IC t 3.77), but its portfolio alpha fell to 0.14%/month (t 0.87), so the
original GNN portfolio remains our best result.

Round 2 (two more tests, pre-registered with a multiple-testing correction,
[reports/alpha_round2_preregistration.md](reports/alpha_round2_preregistration.md)):
- **Volatility management** (scale the long-short book to about 10% annual volatility using its last 6 months):
  Sharpe 0.29 to 0.39, max drawdown -47% to -27%, 6-factor alpha t 2.00 (bar 1.96, met barely).
- **Direction matters:** customers' returns predict their suppliers' next-month returns (t 2.77, bar 2.24, met);
  suppliers' returns do not predict customers' (t 0.27), the direction Cohen & Frazzini (2008) found.

**Implementation:** [reports/IMPLEMENTATION.md](reports/IMPLEMENTATION.md) describes the monthly run, a live
pipeline that scores the latest month and writes the target book, and a paper-trading log to judge the strategy on
months the model has never seen.

![Long-short growth of $1 by model](reports/figures/v2_longshort_wealth.png)

## How we kept the tests honest

- **Point in time.** Every link is used only while active; quarterly and monthly graph snapshots contain only
  relationships recorded by that date. Identifiers are joined on PERMNO/GVKEY/CUSIP, never on tickers.
- **One observation per announcement.** Firm-pair regressions overstate t-stats because pairs from the same
  announcement are not independent.
- **Placebos.** Every graph result is compared with hundreds of randomly relabeled graphs of the same shape.
- **Fair comparisons.** Linked firms are compared with unlinked firms in the same group.
- **Walk-forward.** Models are trained only on earlier years and tested on the next.
- **Pre-registration.** The healthcare test, the follow-up hypotheses, network momentum and the GNN were all
  written down before the data was pulled or the code was run, and results are reported against those plans,
  including the ones that failed.
- **Costs and turnover.** Backtests report measured turnover and returns at several cost levels.

## Repository layout

```
config.py, common.py         universe, dates, windows and shared loaders (earnings-propagation part)
run.py                       python run.py pull | build | test | all
idmap.py, step1_*.py         WRDS pulls: IDs, Compustat, CRSP daily, SPY, OptionMetrics
step2_*.py                   Revere edges, name review, supplier/customer/competitor graphs
step3_*.py                   events, abnormal returns, EPS and options-implied surprises
step4-7_*.py                 event-level tests, robustness, segments, same-group control
step8_snapshots.py           quarterly point-in-time graph snapshots
step9_panel.py               firm-quarter table
step10-19_*.py               baseline model and backtest, follow-up hypotheses, volatility tests, volatility GNN
gnn.py                       two-layer GraphSAGE-style GNN in numpy (volatility horse race)
nm_pull.py, nm_build.py      network momentum: broad CRSP universe, Revere by CUSIP, monthly graphs
nm_tests.py, nm_extra.py     Fama-MacBeth, deciles, placebos, turnover and costs
nm_turnover.py               lower-turnover test (3-month holding, smoothed signal)
nm_gnn.py                    SIGN-style relational GNN vs linear benchmarks, walk-forward
nm_pull2.py, nm_build2.py    final GNN data: volume, book equity, factors, ETFs; features and typed links
nm_gnn2.py                   final GNN (PyTorch relational graph attention) vs benchmarks
nm_portfolio.py, nm_facts.py portfolio backtest vs SPY / 60-40 / equal-weight; numbers for the deck
reports/                     pre-registrations, NVIDIA spot-check, results PDF, charts and their build scripts
```

## Running it

You need WRDS access to CRSP, Compustat, FactSet Revere and OptionMetrics. The `wrds` package will prompt for
Duo once per pull.

```bash
python -m venv .venv && source .venv/bin/activate
pip install wrds pandas numpy
export WRDS_USER=your_wrds_username
python run.py all                          # earnings propagation, semiconductor universe
UNIVERSE=healthcare python run.py all      # healthcare replication
python nm_pull.py && python nm_build.py && python nm_tests.py && python nm_extra.py && python nm_gnn.py
```

Dates are kept as `YYYY-MM-DD` strings throughout (pandas date parsing crashed on Python 3.14 in our setup),
and scipy is not required.

## Limitations

- About 20 earnings-related tests were run, so one or two t-stats near 2 are expected by chance; the
  placebo tests and pre-registrations are there to guard against that.
- Compustat report dates have no time of day, and no analyst consensus was available.
- Revere start dates are when FactSet recorded a link; links dated 2003-04-03 are the database start.
- The learned graph is a simple correlation graph, not the full graph-learning method of Pu et al. (2023).
- The cost model is simple (fixed cost per trade, equal weights); it does not model market impact in small stocks.

## References

- Cohen, L. & Frazzini, A. (2008). Economic Links and Predictable Returns. *Journal of Finance*.
- Menzly, L. & Ozbas, O. (2010). Market Segmentation and Cross-predictability of Returns. *Journal of Finance*.
- Thomas, J. & Zhang, F. (2008). Overreaction to Intra-industry Information Transfers? *Journal of Accounting Research*.
- Ali, U. & Hirshleifer, D. (2020). Shared Analyst Coverage: Unifying Momentum Spillover Effects. *Journal of Financial Economics*.
- Pu, X., Roberts, S., Dong, X. & Zohren, S. (2023). Network Momentum across Asset Classes. arXiv:2308.11294.
- Rossi, E. et al. (2020). SIGN: Scalable Inception Graph Neural Networks. arXiv:2004.11198.
