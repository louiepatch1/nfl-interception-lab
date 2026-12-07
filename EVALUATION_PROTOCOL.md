# Evaluation protocol (locked 7 December 2026)

This file fixes how the interception model is chosen and judged. It was committed before the model's settings were tuned. Changing it later requires a dated entry in the decision log in DEVELOPMENT.md.

## Question
For a schedule-matched starting QB in a regular-season game, what is the probability of at least one interception, using only information available before that week?

## Data
- nflverse weekly player stats and schedule, regular season, 2018 onward.
- Outcome: `one_plus` = 1 if the starter threw at least one interception.
- Pre-game inputs: earlier weeks' starts only, plus the schedule's `spread_line` and `total_line` for the target game. The schedule stores one late betting line per game, close to the closing line, so historical replays use slightly later information than a mid-week user would have.
- Replay assumes the actual starter is known before kickoff. Starter uncertainty is reported separately in the weekly view and is not part of these scores.

## Periods
| Period | Target games | Use |
| --- | --- | --- |
| Warm-up | 2018–2019 | History only, never scored |
| Tuning | 2020–2024 | Choose model settings by mean log loss |
| Validation | 2025 | Scored once with the settings chosen on tuning |
| Inspected 2026 | 2026 weeks 1–13 | Reported, but already looked at, so not a clean test |
| Test | 2026 week 14 onward, and later seasons | Untouched. Never used to choose or change anything |

Disclosure: before this protocol, exploratory runs on 7 December 2026 looked at aggregate 2023–2026 week 13 scores for a few similar model variants. 2020–2022 and the test period were not looked at. The validation season (2025) is therefore not fully fresh. The test period is the only clean evaluation.

## Comparisons
- Constant 50%.
- Expanding league rate (share of earlier starts with 1+ interception).
- The previous app model (equal-weight QB and defence frequencies).

## Metrics
- Log loss (primary) and Brier score. Lower is better.
- Difference against each comparison, with a 95% interval from a bootstrap that resamples whole weeks, because games in the same week share conditions.
- Calibration table by forecast band, with counts.
- Results reported by period and by season.

## Rules
- Each week is predicted using only strictly earlier weeks.
- No setting is changed after viewing test-period results. A new model version starts a new test period from the week it is locked.
- Forecast accuracy is not profitability. Market comparison needs timestamped two-sided prices and is reported separately.
