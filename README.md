# Soy oil price model (Indore refined, Rs per 10 kg)

Gives a **one-day** call each morning: UP, DOWN or NO CLEAR CALL.

## Every morning (Monday to Saturday, before 9:00 in India)
1. Look up last night's % change in Chicago soyoil (CBOT ZL), close to close.
2. Run `python predict.py --auto --chicago 1.5` (your number in place of 1.5).

Indore rates download by themselves from sopa.org. The forecast is saved in `forecast_log.csv`; the first one of the day stands.
If more than one Chicago night is needed (after an Indore holiday), the program says so. Type 0 for a night Chicago was closed.
On most Mondays there is no new Chicago close, so the answer will nearly always be NO CLEAR CALL. That is normal.

`python predict.py --review` updates the running score in `SCORE.md`.
`python predict.py --rate 1395 --before 1390 --chicago 1.5 --no-save` tries numbers without recording them.
`python test_dates.py` checks that the daily program uses the same information as the tested model.

Fully automatic Chicago prices are NOT working yet. Yahoo's download address (query1.finance.yahoo.com) has a
robots file that forbids automated use, so it was removed.

## News report (no typing needed)
`python news_today.py` fetches Indore rates, the Malaysian palm oil price (mpoc.org.my) and headlines, and shows which way the news leans, why, and any duty warning.
**Its direction failed testing (a coin toss). Use it as a news reader and duty alarm, not to decide when to buy or sell.**
Needs `pip install torch transformers`, about 8 GB of disk and 16 GB of memory. `python news_today.py --review` shows its score on new days.
Palm oil prices are saved in `data/palm.csv` on each run; the site shows only the last 10 trading days, so run it at least once a week.

## Final test (Jan to 6 Oct 2026, not used for tuning)
- 230 days, 93 calls: 60 right, 21 no change, 12 wrong.
- Leaving out no-change days: 83% right (likely range 74 to 92%).
- The 6 Oct test day used an unfinished Chicago price (see Data). It was an UP call that ended in no change. Without it: 92 calls, 60 right, 20 no change, 12 wrong.
- Average price error was not better than assuming no change. Trust the direction more than the rupee figure.
- Acting after the day's rate had already moved: 53%, a coin toss.
- News score made results worse, so it is shown for information and duty warnings only.

## Data
- Indore rates: sopa.org, 2023 to 2026. The lower figure of each daily range is used.
- Chicago soyoil (ZL): Yahoo Finance data via github.com/Neto25-creator/machine-learning-soja, to 5 Oct 2026. The last row (5 Oct, 69.76) was saved at 11:56 UTC, before Chicago closed, so it is not a final close. It must be replaced when new data is added.
- **All prices in one table: `data/all_prices.csv`** (2 Jan 2023 to 31 Dec 2026, one row per date). Built by `build_prices.py`.
  - Indore: SOPA. Chicago: Yahoo copy in github.com/BMR-Com/cftc-cot-full, nearest contract. Malaysia: TradingView copy in github.com/VoltXCIV/ChronoGaze, benchmark contract; official MPOC settlements for 16 to 30 Dec 2026.
  - An empty cell means no price for that market that day (closed, or not yet final). Nothing is filled in.
  - TIMING: Chicago's price for a date is known only after midnight in India, so a morning forecast may use only earlier Chicago and Malaysia rows.
  - Both futures series change contract month from time to time, which adds small jumps. Malaysia's are marked in `note`; Chicago's are not.
- **Same table in Rs per 10 kg for all three: `data/all_prices_rs.csv`** (`python build_prices_inr.py`). Exchange rates in `data/fx.csv`: US Federal Reserve via github.com/datasets, and rupee rates from 25 Dec 2026 from a Yahoo copy. Import duty, freight, refining and tax are not included.
- Chicago after the older file: `data/cbot_soyoil_late2026.csv` (5 Oct to 30 Dec 2026), same source.
- Malaysian palm oil, Jun 2022 to Jul 2026: `data/palm_history.csv`, from github.com/tngkuanas/StatArbFCPO (originally TradingView). Neither project states a licence.
- USD/INR and Brent: github.com/datasets. Tested, not used in the final model.
- News: `data/news.csv` has 81 Business Standard headlines. `data/news_gdelt.csv` has 11,923 from the GDELT Project (gdeltproject.org), wording taken from the web link.
- Model contest and news test results: see MODELS.md. To rerun: `pip install torch chronos-forecasting`, then `python pipeline.py`.

## Rebuild
`python backtest.py` (comparison), `python errors.py` (mistakes), `python final.py` (final test and model.json).
Do not keep adjusting the model to improve the 2026 score: that would spoil the test.

This is a statistical estimate, not a guarantee or financial advice.
