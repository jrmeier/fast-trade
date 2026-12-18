# Daily confidence research

These [historical campaigns](../research/campaigns/README.md) depend on archived inputs. For a runnable example, see the [swing workflow](SWING_RESEARCH.md).

On 2026-10-28 numerical research was paused because both a standalone
anonymous-memory checker and the Ubuntu `memtester` binary reproduced memory errors.
Three saved research files also had corrupted cached views; direct reads matched their
original checksums, and targeted cache eviction restored ordinary reads. That does not
resolve the memory fault. Both option-context actual runs remain unaccepted, and no
strategy has verified the $30 net/calendar-week target. The local integrity report is archived under `reports/weekly_target_72h_20261028/integrity_diagnosis_001/REPORT.md`. The next forecast-combination protocol and core source drafts have been
reviewed and corrected statically, but no numerical tests have run. Execution awaits
host recovery, implementation completion and fresh input qualification.

The research target is $30 net per calendar week, including cash waiting time,
with $5,000 total starting cash, $1,000–$2,000 positions, daily decisions,
and a typical $1,500 ticket held for several days. This is 2% of the
ticket allocation and 0.6% of starting account cash. Deployed-time ratios remain
secondary diagnostics; they cannot satisfy the calendar-income target.
The original simulator permits one funded long/cash position at a time. A position uses
at most $1,500, including entry costs; no new position opens below $1,000 cash.
Weekly returns use the initial $1,500 allocation, include cash weeks, and are
not a percentage of gross turnover. Profits above the position budget remain cash.

Run the forecast campaign:

```bash
venv/bin/python scripts/run_daily_forecast.py \
  --config research/campaigns/daily_forecast_example.yml --output "$(ft archive-path)/reports/daily_forecast/NEW_RUN"
```

The default configuration evaluates 3,675 policies: 21 model configurations,
seven causal feature families, five holding horizons, and five probability
thresholds. Techniques include regularized logistic models, boosted trees,
random forests, extra trees, nearest-neighbor analogs, naive Bayes, linear SVMs,
return regression, and empirical trend/volatility regimes. Probabilities predict
whether net trade returns clear the horizon-adjusted weekly target.

Each annual test fold trains on prior history and calibrates probabilities on
the preceding 180 days. Only matured labels enter either fit. Known daily-close
features execute at the following open, and scheduled exits execute at later
opens. Fees are 0.6% per side plus 0.02% slippage, reused conservative research
assumptions rather than a statement about a current exchange fee tier.

Search uses 2020–2022. Selection is saved before later evaluation on 2023–2026.
These local historical datasets were inspected in earlier research; later
evaluation is chronological diagnostic evidence, not a new independent holdout.
Reports retain rejected models, failures, weekly dollar P&L, actual trades,
probability calibration, buy-and-hold/cash references, and a four-week-block
bootstrap interval for the mean weekly return. Sparse high-confidence samples
remain sparse; a high predicted probability alone is not evidence of an edge.

The runner requires the existing trusted local BTC daily cache named in the YAML.
It preserves that cache and writes a standalone Polars input with hashes. Use
a new output directory for every run.

For direct rule controls across BTC, ETH, LTC, BCH, ETC, LINK, and XLM:

```bash
venv/bin/python scripts/run_daily_rule_controls.py \
  --config research/campaigns/daily_forecast_example.yml --output "$(ft archive-path)/reports/daily_forecast/NEW_CONTROLS"
```

This reuses the existing causal expert bank for 1,680 policy variants across
trend, momentum, breakout, RSI/Bollinger reversion, pullback, volatility breakout,
and volume momentum. One training-selected policy per family is frozen before
later evaluation. Lower-fee replay is diagnostic and does not reselect winners.

The legacy EvolverMax scorer also supports an explicit `weights`/`constraints`
policy. The active configuration removes trade-count rewards and rejects
insolvency, insufficient trading, excessive percentage drawdown, and failure to
clear the requested benchmark. Legacy flat-weight configurations remain readable
for reproduction. Early stopping now has an improvement counter independent of
population refresh, and the active patience is 64 generations.

## Persistent local research campaign

The authorized research deadline is October 31, 2026, 00:54:23 UTC. The current
checkpoint and complete experiment paths are in
`reports/weekly_target_72h_20261028/status.json`. No strategy has demonstrated
the target with adequate statistical support. No live orders are part of this work.

The monthly expected-return campaign uses four model families with strictly
matured training labels, frozen candidate selection, and funded next-open trades:

```bash
venv/bin/python scripts/run_weekly_return_campaign.py \
  --config research/campaigns/weekly_return_campaign.yml --output "$(ft archive-path)/reports/weekly_target_72h_20261028/NEW_RETURN_RUN"
```

`research/campaigns/weekly_flow_campaign.yml` adds paired price-only, volume, and taker-flow feature
sets on qualified local Binance BTC/ETH history. These are auxiliary predictors;
fills remain Coinbase daily prices. Source day D is assumed available at D+2,
without certified receipt times. Missing or conflicting observations are excluded,
and missing histories are never filled. The fixed residual-reversal and flow
absorption experiments retain their controls and all failures separately.

`research/campaigns/weekly_flow_six_asset.yml` extends the same paired feature comparison to qualified
BTC, ETH, ETC, LTC, LINK and XLM observations from 2018–2023. The combined data
release preserves excluded days and source lineage. Run fixed absorption and its
controls with `scripts/run_daily_flow_events.py --config research/campaigns/daily_flow_events_six_asset.yml
--output "$(ft archive-path)/reports/weekly_target_72h_20261028/NEW_FLOW_EVENTS"`.

The newer campaigns use 0.9% per-side taker fees plus 0.02% slippage as a
US entry-tier scenario. The user confirmed US residence on October 28, 2026.
Coinbase's [September 16 fee announcement](https://www.coinbase.com/blog/were-lowering-fees-for-many-active-traders-on-coinbase-advanced)
publishes 0.9% taker and 0.5% maker entry rates for the US; the user's actual
account tier remains unverified. Earlier runs above retain their original 0.6% assumption;
lower-cost sensitivities do not establish maker fills or an available fee tier.

The current weekly campaign YAMLs set `initial_cash_usd: 5000` following the
user's confirmation. Earlier immutable runs retain their original starting cash.
The fixed flow experiment retains both $1,500 and $5,000 scenarios and now reports
$5,000 as primary; smaller reserves are a funding sensitivity.

The broader-market study in
`reports/weekly_target_72h_20261028/broad_market_forecast/real_run` compares
four fixed model families with price, coverage and market-breadth features on
identical eligible dates. All 96 funded scenarios completed, including one or
three positions and an extra execution-delay sensitivity. None reached $30
net per full calendar week over the 250-week evaluation. Every breadth-augmented
scenario lost money. The independent review reconciled all trade ledgers,
696 monthly training samples and 293,664 calibration labels. Sparse source
coverage, previously exposed history and numerical sensitivity in one Extra
Trees replication remain explicit limitations. This study provides no selected
strategy for live trading; its original inputs, code and outcomes remain frozen.

The subsequent fixed ETH funding study retained seven forecast arms and fourteen
funded cases. Independent reconstruction verified all 154 monthly fits and all
account ledgers. Adding funding worsened forecast error in both evaluation years;
every case lost money. Its complete evidence remains under
`reports/weekly_target_72h_20261028/continuous_funding_forecast`.

The user subsequently authorized public data downloads. Six daily macro series
from FRED, with official publication metadata and a separate Cboe VIX crosscheck,
are saved under `reports/weekly_target_72h_20261028/public_macro_data`.
These are current revised histories, not a certified historical publication
panel. Daily observations can have weekly publication schedules, so availability
must be established before feature construction. A separate public Coinbase
candle comparison reproduced all 19,772 stored candles across the seven assets,
with no OHLCV discrepancies at the declared numerical tolerance. Existing
research inputs were preserved.

The earned-volume fee replay is saved under
`reports/weekly_target_72h_20261028/volume_fee_replay`, with independent verification
under `volume_fee_review`. All 64 constant-fee daily, trade and weekly ledgers
reproduced before the 64 adaptive-cost cases ran. The scenario uses the current
public Coinbase tier table and preceding 30 full UTC days of simulated buy and
sell notional; it does not claim historical or account-specific fee accuracy.
Forecasts and original stop/take eligibility remain fixed. Fifty-six cases
improved and eight stayed unchanged, but none averaged $30 per full calendar
week. The highest observed result was $21.41/week during 2023, with a descriptive
95% interval of approximately [-$7.71, $56.90]. No strategy was selected.

Two bounded ALFRED attempts preserved public-form evidence and download failures
in `macro_vintages` and `macro_graph_vintages`. They obtained no original-release
observations, so the current macro histories remain revised-data research inputs.
Publication lags do not cure revision bias. Any delayed-data sensitivity must
state its assumptions before fitting and cannot establish point-in-time results.

The broader execution-data inventory in `broad_public_coinbase/metadata_001`
contains 496 distinct USD product IDs: the union of 460 locally discovered pairs
and 495 public Coinbase products. Disabled and obsolete products are retained;
no return or liquidity ranking determined inclusion. Its acquisition protocol
requests daily history from 2019-01-01 through 2026-10-23, with explicit gaps,
failure records, raw receipts and resource limits. Independent reconstruction verified all 514,212 candles from 4,960 requests.
There are 493 products with candles, two with successful empty responses and one
failed product, EUROC-USD. Successful request coverage does not imply gap-free
daily history. The original seven assets match on all 18,511 overlapping dates.

The fixed delayed-macro study in `macro_lag_forecast/real_run` completed 828
monthly fits and 72 funded cases, independently reconstructed in
`macro_lag_forecast_review`. Macro inputs worsened all twelve primary forecast
loss comparisons. Two price-only, 28-day, three-position cases averaged above
$30 per week: ExtraTrees $50.83 and Ridge $33.68, with approximately 28% and 33%
open/close drawdowns. Both have descriptive weekly-mean intervals spanning losses
and both lost in 2025. ExtraTrees earned about $8,613 of its $10,065 total profit
from XLM; subtracting its five largest positive trades leaves a loss. These are
historical observations, not a qualified income target or selected strategy.

The audit identified integer truncation in the saved deployed-capital column of
seven cases on 340 dates. The original run is preserved. Separately sealed
Float64 companions under `macro_lag_forecast/corrections` independently reproduce
the funded trade budgets, with all other columns and financial results unchanged.

The separately frozen persistent-trend controls completed 30 funded cases and
16 paired comparisons, all independently reconstructed. A 55/20-day breakout
with a 28-day cap and three positions averaged $34.83 per week in 2023–2026,
with 25.03% open/close drawdown and losses in both 2025 and 2026. Its descriptive
mean interval was [-$16.54, $102.48]; one XLM trade supplied most of its profit.
All sixteen persistent-minus-capped-hold intervals include zero. Longer holding
changes turnover, allocation and exposure together, so these comparisons are not
pure estimates of fee savings. Every case and control remains in
`persistent_trend_controls/actual_run`, with evidence in
`persistent_trend_controls_review`.

The broader eligibility inventory was independently rebuilt for all 1,415,088
product-date rows. Fixed requirements use at least 365 calendar days since the
first observed candle, 90 consecutive observed daily candles, and a trailing
30-day median of low price times base volume of at least $1.5 million. These
requirements yielded 81,575 eligible dates across 194 products; all 302 products
with zero eligible dates remain recorded. Membership uses no future completeness
or current product-status filter. This qualifies historical source support only,
not account permissions or executable liquidity.

The subsequent broader execution study completed 736 monthly fits, 235 funded
cases and 578 comparisons in `broad_execution_forecast/actual_run_002`.
Independent reconstruction passed all ledgers and comparisons, all fit samples,
184 Ridge and 184 sigmoid refits, and 96 predeclared tree refits. Missing entries
block orders without replacement; missing exits retain claims and occupied slots.
Current missing marks are zero with separate stale-value diagnostics. All six
terminal-claim failures across the cost scenarios remain visible.

At the primary 0.9% taker fee and 0.2% slippage per side, ten cases average above
$30 per complete calendar week. Nine have no terminal claim failure; six also
meet the provisional 20% marked drawdown limit. Every mean crosser has a
descriptive interval extending below zero, at least one losing year, and negative
remaining profit after subtracting its five largest positive trades. The
augmented 28-day quantile model with three positions averages $55.72/week with
17.22% marked drawdown, but loses in both 2025 and 2026 and reaches $30 in only
39 of 198 full weeks. Its 2024 profit exceeds its total profit. Neither a mean
crosser nor nominal quantile coverage establishes dependable income or confidence.
See `broad_execution_study/REPORT.txt` and its complete CSV and figure.

The first actual attempt hit a 2 GiB address-space limit and retained all model
failures. A separately frozen resource-only revision raised this to 6 GiB per
process, retaining 16 workers and identical scientific rules. Independent
synthetic equivalence passed before retry. The final actual audit also resolved
one array-reduction-order sensitivity: the source's canonical order reproduced
predictions exactly, and the alternative changed no entry gates or rankings.

Public BTC/ETH daily native network history for 2018-01-01 through 2026-10-23 is
in `public_onchain_data`: six fields, 6,436 asset-date rows and 38,616 non-null
values. Independent raw-response reconstruction passed. The data describes
current corrected history; original publication times and vintages are unknown.
A fixed paired network-feature study is now complete under
`reports/weekly_target_72h_20261028/onchain_forecast_study`. Independent review
verified all 331 cases, 1,000 comparisons and 1,104 monthly fits, with exact
shared baseline models, predictions and ledgers. Seven of eight primary
forecast-loss comparisons worsened after adding the network features. Eight
primary-cost cases averaged at least $30 per week, but all lost money in 2026
and every mean interval extended below zero. The sole primary income increment
with a wholly positive interval came from making no trades instead of losing
money. This provides no selected strategy or supported income target.

The audit records two derived probability-summary differences of one and two
floating-point units, reproduced through different summation orders; underlying
baseline predictions and trades are identical. Failed parity-checker attempts,
300 research-script style findings and the focused coverage shortfall remain
documented. See `onchain_forecast_checkpoint.json` and the complete report and CSVs.
The fixed confidence study is complete in `selected_confidence_study`.
Independent reconstruction verified all 13 accounts, 310 absolute metrics,
28 paired estimands and 6,162 calibration states. Margins calibrated over the
whole candidate universe never traded. Of four margins calibrated over original
top-ranked candidates, one never traded and the other three lost money.
The raw 28-day, three-position control averaged $61.28 per complete calendar
week, but lost money in both 2025 and 2026; its descriptive interval was
[-$32.55, $183.41]. No positive-income confidence result or candidate was selected.
Lower coverage under less conservative bounds is not itself evidence of a bad
method; the practical failure here is poor coverage on the funded, positive-bound
subset and nonpositive income. The full comparison, figure, retained failures
and 86% focused appendix coverage limitation are recorded in
`selected_confidence_checkpoint.json`.

A new public ETF source inventory covers 12 fixed equity, bond, gold, property
and commodity funds. Independent reconstruction verified 76,147 daily rows and
1,740 corporate-action events; all funds share 4,480 observed sessions from
2009 onward. Source files and hashes are under `equity_source_inventory` and
`equity_source_review`. Exact dividend cash timing, historical settlement
calendars and provider OHLC conventions remain qualified assumptions.

The fixed ETF study is complete under `equity_forecast/actual_run_001`:
852 monthly fits, 265 funded scenarios and 1,036 contrasts. Independent audits
verified all original model artifacts, 65,592 exact share-sizing calculations,
1,142,680 daily account rows, and all calendar and forecast diagnostics.
The 16-worker run took 110 seconds, with approximately 6.2 GiB peak aggregate
memory. Its 77 synthetic tests passed; scoped research coverage was 93%, below
the retained 100% coverage threshold.

None of the 168 active scenarios averaged $30 per full calendar week in either
the whole 2015–2026 period or the 2022-onward period. The largest later active
mean was $9.66 for the fixed Ridge, 20-session, three-position base-cost case,
with a descriptive interval of [$0.88, $18.05], 13.0% marked drawdown and a loss
in 2022. This is an observed comparison, not a selected deployment candidate.
Six later passive cases exceeded the mean target, but they are cost/settlement
versions of one SPY/QQQ/DIA portfolio. Its base case averaged $31.84 with an
interval of [-$6.19, $71.65]; the account had already grown to about $13,005
at the start of that later window. No case's mean interval lower endpoint
reached $30, and no whole-period case reached the mean target.

These are price-only, retrospective results with modeled costs and bank-day
settlement, continuous accounts and no dividends, interest or leverage.
Independent floating-point reconstruction crossed a few nonlinear tree
thresholds: 24 calibration rows and one prediction changed under a numerically
equivalent recomputed design. Exact original-design reproduction passed; the
failed review attempt, bounded amendment and sensitivity remain documented.
See `equity_forecast_checkpoint.json` and `equity_study/actual_summary_003` for
the full tables, figure and evidence. The income goal remains unmet.

A separate fixed inventory has acquired Cboe VIX9D, VIX3M, VVIX and SKEW daily
histories for a possible options-context study. Independent reconstruction
conditionally qualifies VIX9D, VIX3M and VVIX on 2,970 common dates from 2015
through the cutoff, with explicit publication-lag and methodology-regime
sensitivities. SKEW is excluded because methodology continuity remains
unresolved. Historical publication timestamps and point-in-time vintages are
uncertified; the inventory establishes no predictive value or strategy.

The paired options-context execution under `equity_option_forecast/actual_run_001`
completed 1,476 monthly fits, 409 account scenarios and 2,044 contrasts in
621 seconds with 16 workers. Its independent account audit reproduced all
66,579 funded entries, 1,016,365 daily rows and 28,616 paired window statistics.
None of the scenarios averaged $30 per full calendar week in either the whole
2020-onward period or the 2022-onward period. Ten of the 24 primary context
increments had positive means, but none had a positive interval lower endpoint.
These accounts start in 2020 and are never reset; their later balances differ
from the preceding ETF study's accounts that began in 2015.

**The original run is not fully accepted.** The model audit completed all
1,476 native replays, 492 calibration refits and 36 predeclared full refits,
with numerical checks passing, but found three unreconciled partition-content
fingerprints. Their original pre-hash bytes were not retained, so successful
numerical reproduction cannot resolve those exact provenance failures.
The failed audit and bounded diagnosis remain under
`equity_option_actual_model_review` and `equity_option_digest_diagnosis`.
An instrumentation-only copy retained the exact bytes used by every partition
fingerprint in an unchanged, separately authorized repeat. That repeat completed
all fits and scenarios in 683 seconds; its independent actual audits are running.
No trading candidate or income claim follows from this qualified execution.

A further public source inventory has acquired 2,040 daily BTC DVOL and 2,040
daily ETH DVOL observations, labeled from March 2021 through October 23, 2026.
Independent reconstruction under `crypto_option_source_review` verified all
4,080 rows and 16,320 OHLC values; these data have not entered a predictive study.
Four fixed daily-versus-hourly comparisons support a conditional start-label
interpretation, but historical publication, revisions and methodology history
remain unresolved. The inventory is qualified for retrospective description
only and does not establish point-in-time vintages.

A separate public Coinbase Advanced book pilot collected 48 snapshots across
eight fixed assets. All 288 displayed $1,000/$1,500/$2,000 buy/sell walks had
sufficient displayed depth and independently reproduced. This short current
sample establishes neither fills nor historical slippage or account routing.

`weekly_portfolio.simulate_opportunities` separates `capital` (the fixed ticket
cap and calendar-return denominator) from optional `initial_cash` (starting
account cash, defaulting to `capital`). Larger cash reserves can fund additional
trades after losses; they neither replenish themselves nor increase ticket size.
Account drawdown, dollar drawdown, and dollar drawdown divided by the ticket cap
are all reported. Increasing idle cash can lower the account drawdown percentage
without improving the strategy's trade risk.

The separate capacity sensitivity permits up to three simultaneously funded,
distinct-asset positions, with the same $5,000 account and $1,500 ticket cap:

```bash
venv/bin/python scripts/replay_ticket_capacity.py \
  --config research/campaigns/ticket_capacity_replay.yml --output "$(ft archive-path)/reports/weekly_target_72h_20261028/NEW_CAPACITY"
```

It replays all sixteen previously frozen selections, without refitting or choosing
among them, with one or three positions. Cash is credited for exits before new
entries; eligible forecasts are ranked by their prior-close score. There is no
leverage or duplicate active asset. The $30 calendar-week dollar target remains
explicit; using more concurrent capital changes exposure and risk. Reports show
returns against both the $1,500 ticket reference and the $5,000 initial account.
Independent reconstruction checks fills, quantities, fees, cash and daily marks.
Source, inputs, configuration and dependencies are frozen; partial runs are
retained and require a new output directory rather than resuming over them.

Replay every already-frozen candidate without refitting or selecting:

```bash
venv/bin/python scripts/replay_cash_reserves.py \
  --run "$(ft archive-path)/reports/weekly_target_72h_20261028/20261028T011621Z-monthly-returns" \
  --output "$(ft archive-path)/reports/weekly_target_72h_20261028/NEW_RESERVE_REPLAY"
```

This compares $1,500, $3,000, $5,000 and $10,000 hypothetical starting cash with
$1,500 tickets. It is a funding sensitivity, not an account-size recommendation.
Inputs, forecasts and source are frozen; the original $1,500 trade ledger must
reproduce before larger-reserve results are accepted.

The deployed-time diagnostic is `7 * net PnL / sum(entry_budget * holding_days)`.
It excludes idle cash time and uses entry budgets including costs. It is an
arithmetic normalization, not a compounded return or expected calendar income.
`scripts/audit_deployed_returns.py` reconciles daily exposure against closed trades,
preserves calendar cash weeks, and resamples paired PnL/exposure blocks for
descriptive intervals. Those intervals condition on already-selected strategies
and do not correct for prior searches. Removing the best trades is a concentration
diagnostic, not a tradable filter or an account-path simulation.
