# Can deep learning beat the current model? (1 January 2027)

**Short answer: not with the data we have.** Nothing passed the rules, so the daily call still uses the current model.

## How it was tested
`python pipeline.py`. Every model forecast the next Indore move for 584 days in 2024 and 2025, learning only from earlier days.
The rules were committed before the full run (commit 57287fb). 2026 was not used.
"Error cut" = how much smaller the error is than saying "no change". "Right" = of the UP/DOWN calls where the rate moved.

| Model | Error cut 2024 | Error cut 2025 | Right 2024 | Right 2025 | Verdict |
|---|---|---|---|---|---|
| **Current model (Ridge)** | 6.7% | 8.1% | 79% | 78% | stays |
| Average of current model and networks | 7.0% | 9.2% | 82% | 81% | fail: gain too small, could be luck (p = 0.17 before correction) |
| Error correction | 6.9% | 7.3% | 82% | 78% | fail |
| Transformer | 6.4% | 7.8% | 78% | 79% | fail |
| Ridge, all inputs | 6.1% | 8.2% | 80% | 80% | fail |
| BiGRU | 5.8% | 7.9% | 77% | 77% | fail |
| LSTM | 5.9% | 7.1% | 77% | 80% | fail |
| Random forest | 6.1% | 5.5% | 76% | 76% | fail |
| Boosted trees | 4.5% | 4.8% | 78% | 76% | fail |
| TSMixer | 2.9% | -1.2% | 77% | 74% | fail |
| Linear network | 1.6% | -3.1% | 74% | 71% | fail |
| Chronos-2 + Chicago (ready-trained) | -1.2% | 1.9% | 80% | 2 calls only | fail |
| Chronos-2, prices only | -6.0% | -0.2% | 12 calls only | 1 call only | fail |
| CNN-BiGRU-Attention, 60 days (paper's network) | -0.1% | -0.9% | no calls | no calls | fail |
| Paper's exact recipe on price levels | -1034% | -430% | 53% | 49% | fail |

The current model was itself tuned on 2024-2025, which gives it some advantage here.

## After-the-fact checks (not part of the rules)
- The paper's network does learn when given an easy artificial pattern, so the code works.
- With a 20-day window it cut error by 4.4% and 2.7% (`posthoc.py`), still worse than the current model. A first look at only three quarters had seemed better than the current model; all eight did not.

## The paper: Li et al. 2025, doi 10.1145/3789297.3789333
- Crude oil, 1990 to May 2025, last 20% as test, one day ahead. Best model: RMSE 3.79, MAE 2.13, R2 0.957.
- "Tomorrow = today" on the same period, calculated here from public EIA prices: RMSE 2.46, MAE 1.30, R2 0.982. The paper does not report this comparison.
- Its text says all Diebold-Mariano p-values are below 0.05, but its Table 4 shows 0.07 and 0.75 for two of the three rivals.

## Other papers used
- Zeng et al. 2023, arXiv 2205.13504: simple linear networks can beat Transformers.
- Chen et al. 2023, arXiv 2303.06053: TSMixer.
- Upadhyay 2026, arXiv 2611.12141: 0 of 160 ready-trained model tests beat "no change" on index futures (abstract read).
- Rahimikia et al. 2025, arXiv 2511.18578: ready-trained models generally do poorly on daily returns (abstract read).
- Wang and Zhang 2026, arXiv 2601.06371: ready-trained models do well on monthly farm prices (abstract read).

## Why the big models do not win
Nearly all the useful information is one number: last night's Chicago move. About 900 days is very little for a network, and the good networks mostly rediscover the same rule (their forecasts are 87 to 93% correlated with the current model's).

## News test (`python test_news.py`, 2023 to 2025 only)
9,759 headlines, 1,545 of them with a clear price meaning. None of the three ways of using them passed.

| | Error cut 2024 | Error cut 2025 | Right 2024 | Right 2025 | Verdict |
|---|---|---|---|---|---|
| Current model (refitted monthly here) | 6.9% | 8.1% | 80% | 78% | stays |
| + all news | 8.0% | 7.9% | 80% | 75% | fail |
| + Indian duty news | 4.1% | 6.8% | 80% | 78% | fail |
| + palm oil news | 7.1% | 7.1% | 80% | 76% | fail |

Limits: the word rules misread some headlines (an Indonesian export duty cut, or scrapping a duty-free quota, can be scored as an Indian duty cut).
Duty news came on only 58 days in three years, too few to learn a reliable size of effect. That does not mean duty changes are harmless.

## Second news test, with an AI reader and no Chicago price (`python news_model.py --test`)
A language model (Qwen3-4B, run locally) says what happened in each headline; fixed market logic turns that into up or down.
On 60 fresh hand-marked headlines it got 88% of price-moving ones right (old word rules: 62%). Marks were made by Claude, not a trader.
It read 5,391 headlines. The forecast still FAILED the rules fixed beforehand:

| News + Indore's own moves | Calls 2024 | Right 2024 | Calls 2025 | Right 2025 | Verdict |
|---|---|---|---|---|---|
| Next rate | 147 | 55% | 62 | 56% | fail (60% needed) |
| 5 trading days ahead | 186 | 44% | 55 | 50% | fail |

"Right" leaves out days with no price change. Higher model confidence did not mean more often right.
Why: market news matches Chicago (+0.26) and Indore's move on the SAME day (+0.20), but only weakly the next day (+0.15; Chicago's close gives 0.44).
News mostly reports moves that have already happened. This diagnosis was made after the result.

## Chicago or Malaysia? (`python palm_test.py`, 879 days, 2023 to 2025)
Link with Indore's move on day t (0 = none, 1 = perfect):

| | Yesterday's close (known that morning) | Same day's close (not known yet) |
|---|---|---|
| Chicago soybean oil | **0.46** | 0.21 |
| Malaysian palm oil | 0.26 | **0.44** |

| Model | Error cut 2024 | Error cut 2025 | Right 2024 | Right 2025 | Verdict |
|---|---|---|---|---|---|
| Current model (Chicago) | 6.9% | 8.1% | 80% | 78% | stays |
| Palm instead of Chicago | 3.0% | -2.1% | 78% | 53% | fail |
| Chicago + palm | 7.7% | 5.9% | 82% | 76% | fail |
| What if the same day's palm close were known | 11.2% | 16.1% | 83% | 88% | not usable: known only at 3:30 pm India time |

Idea to test: Malaysia opens at 8:00 am India time. Its first hour may already show part of the same-day move. This needs palm prices at 8:00 to 9:00 am India time, which we do not have.
Trap avoided: rows stamped 21:00 in the source belong to the NEXT trading day (see build_palm.py).

## Trends and moving averages (`python trend_test.py`, 2023 to 2025)
Owner's idea: compare the trend, not the price. Only % changes and gaps to moving averages are used, so currency and price level do not matter. Rules were committed before the results.

Do they share the same trend? (link, and share of days with the same direction; Chicago and Malaysia up to that morning)

| Trend over | Chicago | Malaysia |
|---|---|---|
| 5 days | 0.51, 72% | 0.47, 68% |
| 10 days | 0.45, 71% | 0.46, 69% |
| 20 days | 0.39, 64% | 0.47, 69% |
| 60 days | 0.21, 55% | 0.64, 73% |

Does the trend point to the NEXT Indore move? (link)

| Known that morning | Chicago | Malaysia |
|---|---|---|
| 1-day change | 0.42 | 0.21 |
| 3-day change | 0.18 | 0.02 |
| 5-day change | 0.12 | -0.01 |
| 20-day change | 0.05 | -0.01 |
| Above 10-day EMA | 0.17 | 0.02 |
| Above 20-day EMA | 0.11 | 0.00 |

Adding these trends to the model (Chicago, Malaysia, both; next rate and 5 days ahead): all six tests FAIL (p 1.00). Model unchanged.
For 5 days ahead, no version beat "no change" on error.
The 1-day link is 0.42 here and 0.46 above because the two tests treat days without a new Chicago close differently.

## Current model on new days, 7 Oct to 31 Dec 2026 (`python test_q4.py`)
67 days, model unchanged. 19 calls: 10 right, 6 no change, 3 wrong (77% right when the price moved; few calls, so uncertain).
Same as yesterday: 47 calls, 22 right, 13 no change, 12 wrong (65%). Always up: 46%. Always down: 54%.
Average error Rs 5.51, no better than "no change" (Rs 5.31).
CORRECTION: the first version said 22 calls, 11 right, 6 no change, 5 wrong (69%). Its Chicago file had unfinished prices on some days (16 Dec: 54.83 instead of 55.98). The prices were replaced, the model was not touched. With the March 2027 contract only: 21 calls, 12 right, 6 no change, 3 wrong.

## What other projects tried (read on 1 Jan 2027)
| Project | What it does | What they report | Our reading |
|---|---|---|---|
| siva-prabaharan/commodity-procurement-engine | Monthly palm and crude forecast, and when to buy stock | Machine learning beat simple history by 2 to 3% at 1 month only. Simple history won at 3 and 6 months. News did not help. Their buying rule saved 0.72% on palm oil if storage costs 10% a year, nothing above about 14% | Most careful of the group; same lessons as ours |
| JordanSchwartzman/us-china-ag-futures-spillovers | Do US farm prices move Chinese prices the next day? | Yes, and it still holds in 2014 to 2026. Trading profit from it mostly vanished | Supports our main idea: Chicago moves first, others follow |
| omarmohdharis/Palm-Oil-Futures | Buy/sell signal for Malaysian palm oil, about 3 days ahead | Sharpe about 0.6 in 2021 to 2026; only acts when confident | Modest, honestly described; not a proven system |
| Neto25-creator/machine-learning-soja | Brazil soybean price 1 to 4 days ahead (XGBoost, 72 inputs) | "99.6% accuracy" on one 4-day test | On those 4 days its error was 0.49 and "no change" was 0.48, so no gain shown |
| tngkuanas/StatArbFCPO | Palm oil spread trading | "70% win rate, 46% a month" | NOT real: the code draws wins at random with a 70% chance (`run_intraday_scalper_simulator.py`, line 97). Its own luck check failed, and its soybean oil version lost 24% |

## What could help
New information rather than bigger models: palm oil prices at 8:00 to 9:00 am India time, Indian futures, and more years of Indore rates.
The average of current model and networks may be run beside the daily call in 2027, as a trial only.
