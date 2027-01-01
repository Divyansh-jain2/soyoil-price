# Instructions for Claude Code

The owner sells soybean oil cartons in India and wants a daily UP / DOWN / NO CLEAR CALL forecast for the Indore refined soy oil rate (Rs per 10 kg). They are not a programmer: explain things in simple words.

Read README.md, common.py, backtest.py, final.py, predict.py, sentiment.py and model.json before changing anything.

## What is done
- Indore rates from sopa.org: 2 Jan 2023 to 31 Dec 2026, lower figure of each daily range.
- Chicago soyoil (Yahoo ZL=F) only up to 5 Oct 2026.
- Main finding: Indore's move on day t follows the Chicago close of the night before (correlation 0.44). That close is known before the Indian market opens.
- Locked model: Ridge regression on Chicago's overnight change (capped at 3%) and Indore's last move. It calls only if the expected move is 0.3% or more, which needs a Chicago move of about 1.2%.
- Tuned on 2024-2025. Final test 1 Jan to 6 Oct 2026: 93 calls in 230 days, 60 right, 21 no change, 12 wrong. The rupee estimate did not beat "no change" on average error.
- After the day's rate has moved, the next day is a coin toss (53%).
- News scores made results worse, but there were only 81 headlines. News is used only for information and duty warnings.

## Progress (1 Jan 2027)
- Step 1: done for Indore (sopa.org works, no robots rules found). Yahoo's robots file forbids automated downloads, so Chicago is typed by hand for now.
- Step 2: done. `test_dates.py` checks 1,109 past days plus Saturday, Monday, holiday and midnight cases.
- All three prices by date: `data/all_prices.csv` (original units) and `data/all_prices_rs.csv` (all in Rs per 10 kg). Start new work from this table.
- Step 3: done: 19 calls, 10 right, 6 no change, 3 wrong (corrected Chicago prices, see MODELS.md). Download sites checked and NOT usable by a program: Yahoo query1, data.nasdaq.com, Investing.com, Barchart, CME, Stooq. Do not work around their blocks.
- Step 4: started. SOPA's page shows no publishing time. At 16:33 India time on 1 Jan 2027 that day's rate was not up yet (or it was a holiday). Check on more days.
- Step 5: done for now. `collect_news.py` gathered 11,923 dated headlines from GDELT (open data), 2023 to 2026. Gaps: 23 Mar 2023 and 14 Jun to 1 Jul 2025 have no GDELT file.
  News FAILED the test (`test_news.py`, rules committed before the result), so it stays out of the daily call. See MODELS.md.
- AI news reader and news-only direction model: built and tested, FAILED (see MODELS.md). `news_today.py` runs daily as a news reader, duty alarm and palm oil price recorder.
- Palm oil PRICES tested: yesterday's palm close does not improve the model; the same day's palm move is closely linked to Indore. Trends and moving averages tested too: Malaysia shares Indore's long trend best, but old trends do not predict the next rate (all six tests failed). Next idea: palm price at 8:00 to 9:00 am India time.
- SOPA: the 1 Jan 2027 rate was still not published at 19:49 India time (or it was a holiday).
- Model contest: done. Nothing beat the current model. See MODELS.md.
- Step 6: saving and scoring done (`forecast_log.csv`, `SCORE.md`). Schedule not set up.

## Do this in order
1. Install requirements.txt and run `python predict.py --auto`. It has never been tested on the live sites. Fix download or parsing problems. If a site is blocked, tell the owner the exact domain to allow. Do not bypass blocks or robots rules.
2. Check the dates: use only completed Chicago closes, handle Saturdays, Mondays and holidays, and never use information that was not available that morning in India.
3. Download the missing Chicago data and check that it matches the old file where dates overlap. WITHOUT changing the model, test it from 7 Oct to 31 Dec 2026. Report right, no change and wrong, and compare with "always up" and "same as yesterday".
4. Find out what time SOPA publishes its rate, if possible, and say whether the owner can really act before the price moves.
5. Collect many more dated edible oil headlines from sites that allow it. Improve the news part using data up to 2025 only. 2026 has now been seen, so it is no longer a clean test. Add news to the model only if it clearly helps, then judge it on new days from 2027.
6. Make the daily run save every forecast BEFORE the result is known, and keep a running score in the repo. Once it works, show the owner how to schedule it every morning, Monday to Saturday, before the Indian market opens.

## Rules
- Never invent prices, news or results. If data is missing, say so.
- Do not keep adjusting the model to make past results look better.
- Report bad results as clearly as good ones.

## Finish each session with
Today's call, expected rate, usual range, effect per carton of 12 x 1 litre (10.92 kg), any duty warning, the running score, and what is left to do. Save the work to the repo.
