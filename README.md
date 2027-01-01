# Soy oil price model (Indore refined, Rs per 10 kg)

Gives a **one-day** call each morning: UP, DOWN or NO CLEAR CALL.

## Use it with Claude Code
Unzip, open Claude Code in this folder and say:
> Install what predict.py needs, run `python predict.py --auto`, fix any download problem, then show me today's call.

Without internet data: `python predict.py --rate 1395 --before 1390 --chicago 1.5 --news "headline"`.
`python predict.py --review` compares saved forecasts with the real rates.

`--auto` and `--review` have NOT been tested against the live sites. Manual mode has been tested.

## Final test (Jan to 6 Oct 2026, not used for tuning)
- 230 days, 93 calls: 60 right, 21 no change, 12 wrong.
- Leaving out no-change days: 83% right (likely range 74 to 92%).
- Average price error was not better than assuming no change. Trust the direction more than the rupee figure.
- Acting after the day's rate had already moved: 53%, a coin toss.
- News score made results worse, so it is shown for information and duty warnings only.

## Data
- Indore rates: sopa.org, 2023 to 2026. The lower figure of each daily range is used.
- Chicago soyoil (ZL): Yahoo Finance data via github.com/Neto25-creator/machine-learning-soja, to 5 Oct 2026.
- USD/INR and Brent: github.com/datasets. Tested, not used in the final model.
- News: Business Standard edible oil headlines. Only 81, about two a month.

## Rebuild
`python backtest.py` (comparison), `python errors.py` (mistakes), `python final.py` (final test and model.json).
Do not keep adjusting the model to improve the 2026 score: that would spoil the test.

This is a statistical estimate, not a guarantee or financial advice.
