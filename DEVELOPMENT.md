# Development backlog and decisions

## Backlog

| Priority | Status | Requirement |
|---|---|---|
| 1 | Implemented | Fix Streamlit AppTest path and cover ingestion, starter reconciliation, chronology, calibration and fixture status offline. |
| 1 | Blocked on access | Verify the hosted app and deployment revision. On 24 November 2026, the app URL redirected to Streamlit's access-or-not-found page. Confirm deployment and viewer permissions in Community Cloud. |
| 2 | In progress | Isolate nflverse ingestion and reconciliation. Add feed publication timestamps, bounded retries, stale-data detection, and automated schema and coverage monitoring. |
| 3 | In progress | Reproduce original coverage and retrospective baseline. Add common-target benchmark comparisons, paired uncertainty estimates respecting game and QB dependence, point-in-time source availability, and a final untouched holdout before evaluating individual probability models. |
| 4 | In progress | Show schedule retrieval time, distinguish kickoff from score availability, and flag unconfirmed starters. Add season rollover handling, fixture usability when player data is unavailable, and provenance for any future lineup source. |
| 5 | Pending | Identify a permitted historical QB interception prop dataset with timestamped two-sided quotes. Establish settlement rules, match coverage, and pre-kickoff deduplication before comparing de-vigged prices on the same held-out outcomes. |
| 6 | Pending | Verify the deployment against a known revision and add automated health checks once access is available. |

## Decision log

- 8 December 2026. Issue #24, after merging `main` (compact view from #25, one-decimal percentages): the QB picker and "Why this number?" expander now sit under the This week table in both the compact and the full view (`render_why` is called from `render_weekly`, not only from `render_full_table`), so it is not hidden by the compact view being on by default. The step text is unchanged. Tested in `tests/test_compact_view.py`.
- 8 December 2026. The live app stopped with `ImportError` at `app.py` line 9 (`from weekly import ... uk_kickoffs ...`). Every merged version of `main` from #17 to #33 imports cleanly, so the code was not broken: Streamlit Cloud reran the new `app.py` while still holding an older `weekly.py` in memory from before #30 added `uk_kickoffs`. `app.py` now catches that `ImportError`, reloads the project's own files (`LOCAL_MODULES`, in dependency order) and imports again. No calculation changed. `tests/test_app_imports.py` checks every name imported between our own files exists, that `LOCAL_MODULES` lists every file the app loads in a safe order, and that the app runs with a stale `weekly` lacking `uk_kickoffs` (this test reproduces the live error on the old `app.py`).
- 8 December 2026. Issue #25: the This week table has a "Compact view" toggle (`st.toggle`, on by default) above it. Compact view shows only Value check, QB, Model odds (the "Fair odds (decimal)" column renamed for this view) and Best price: the best under price when the value check says under, otherwise the best over price (including rows with no value flag). Built by `compact_table()` and `best_price()` in `weekly.py` from the already sorted and formatted table, so row order, dashes and "Odds due Thursday" match the full view. Turning the toggle off shows the full table unchanged (`render_full_table`). Display only: no probability, price or value check is changed. Tested in `tests/test_compact_view.py`; `tests/test_no_report_label.py` now switches the toggle off because it checks the full table.
- 7 December 2026. Issue #23: every `capture_odds.py` run that reaches The Odds API (normal and `--closing`) appends the time (UTC) and the credits left from the `x-requests-remaining` header to `data/odds/api_credits.csv`, even when no quotes are captured. The API key is never saved. The Research tab shows the newest line under "Model versus saved bookmaker odds" as "Odds API credits left this month: N of 500", with a yellow warning under 100 credits and "Credits not checked yet" when there is no file. Tested in `tests/test_api_credits.py`. After Codex review: if a later API request fails, `capture()` now passes the last balance the API reported on the error, and `capture_odds.py` saves it before failing. The capture workflows still skip their save-to-data-branch step when a run fails; changing that needs an edit in `.github/`, left for LP.
- 7 December 2026. Issue #24: the This week tab has a QB picker and a "Why this number?" expander that walks through how P(1+ INT) is built (history, raw and shrunk rate, defence factor, game-script factor, expected attempts, expected INTs). `model.predict()` now also returns read-out columns (raw counts, weighted counts, raw rate, league rate, shrinkage strength, game-script factor); the probability calculation is untouched and a test pins the old probabilities on sample data. QBs with no estimate get a short message.
- 7 December 2026. Issue #19: on the This week tab, rows with no saved odds now say "Odds due Thursday" in Value check, and empty market cells show a dash (–) instead of "None". Streamlit 1.68 always writes "None" in an empty number cell (pandas Styler `na_rep` is ignored for empty cells, checked in a headless render), so the market number columns are shown as right-aligned text formatted the same way as before. This is display only: `weekly.market_display` runs after the value-first sort, and `paper.value_check` and `odds.market_view` are unchanged. One side effect: clicking those column headers now sorts them as text.
- 7 December 2026. Issue #18: kickoff times on the This week and Fixture archive tabs are now shown in UK time (`Europe/London`), e.g. `Mon 14 Dec 18:00`, converted from the schedule's US Eastern `gameday` + `gametime` by `uk_kickoff()` in `weekly.py`. A missing time shows the date only. Display only: `kickoff_times()` in `odds.py` and every before-kickoff cut-off still use US Eastern and are unchanged. Tested in `tests/test_uk_kickoff.py`.
- 7 December 2026. Issue #20: before the week's injury reports, the This week table's Injury report cell reads "No report yet (typical rate used)" and the Chance of starting column has hover help explaining the typical rate. This is a display-only relabel in `render_weekly` (`weekly.py`); `weekly_table`, `starter_candidate()`, `starters.py` and frozen forecasts are unchanged, so the numbers are the same. Tested in `tests/test_no_report_label.py`.
- 7 December 2026. Issue #22: a "How this works" link to the plain-English explainer (https://claude.ai/artifact/FvcSjSeN8Fq4EnZysckV8N) now sits just under the title caption in `app.py`, above the tabs, so it shows whichever tab is open. Streamlit opens markdown links to other sites in a new tab. Tested in `tests/test_explainer_link.py`.
- 7 December 2026. Issue #21: percentage columns on the This week and Research tabs now show one decimal place (93.9% rather than 93.86%). Streamlit's built-in `"percent"` format always shows two decimals, so `weekly.py` passes `st.dataframe` a display-only copy scaled to percentage points (`as_percent`) with the format `%.1f%%`. After #19 turned the market columns into text, those (Market P(1+ INT), Model expected return) are written with one decimal by `_shown_number`. Stored data, the forecast ledger, the value check and every calculation keep full precision; nothing is rounded. Checked in a local browser render (Streamlit 1.68.0) and tested in `tests/test_percent_format.py`.
- 7 December 2026. Issue #16: the This week tab now opens with a caption saying when the saved odds were last captured, using the newest `quoted_at_utc` in the saved odds (shown in UTC), or "No odds captured yet" when there are none. The helper lives in `weekly.py` so `odds.py` (high risk) is unchanged. Tested in `tests/test_odds_captured.py`.
- 7 December 2026. First autopilot test (issue 13, PR 14): Codex reviews only when a PR is opened or on an `@codex review` comment, not on later pushes, and auto-merge cannot be switched on once a PR has nothing pending. Added `.github/workflows/codex-review-gate.yml`, a `codex-review` commit status that passes only when Codex's review summary covers the PR's latest commit with no open findings. With it required on `main`, auto-merge can be switched on when a PR opens and still waits for Codex.
- 7 December 2026. Issue #13: the README now has a "How autopilot works" section explaining in nine plain sentences how a `ready` issue is built by Claude, reviewed by Codex, tested and merged, and how to pause it. `tests/test_readme.py` checks the section exists and has 5 to 10 sentences.

- 7 December 2026. LP chose to save captured forecasts and odds to a separate `data` branch so `main` can be protected for the AI development loop. The capture workflows read and write `data/` on that branch; the app reads it from raw.githubusercontent.com with a 15-minute cache and falls back to the copies in `main`. The files in `main` stop updating from this point.

- 7 December 2026. LP chose to show market decimal odds, best available over/under prices and a value check in the weekly table, overriding the PRD's no-live-signal default. Value = model probability × best price − 1 ≥ 5% on either side, with a warning that the edge is unproven. Paper results of these flags will be evaluated from the forecast ledger.

- 7 December 2026. Chance of starting comes from nflverse injury reports: the share of incumbents (previous game's starter) who started, by final designation (Out, Doubtful, Questionable, not listed but missed practice, not listed), smoothed by one start and one non-start. Rates for the current season use completed seasons only. Candidate order: schedule-listed QB, else incumbent unless Out or Doubtful, else highest-ranked depth-chart QB not ruled out.
- 7 December 2026. PRD v1.0 (project files) adopted as the product baseline. To respect its out-of-scope rule on live bet signals, the weekly table shows the market's no-vig probability for context but not best available prices.
- 7 December 2026. Market data: The Odds API `player_pass_interceptions`, US sportsbooks only, captured three times a week by GitHub Actions into data/odds/interception_odds.csv. No free historical prop dataset exists, so the market comparison is built prospectively from the first capture onward.

- 7 December 2026. Evaluation protocol locked in EVALUATION_PROTOCOL.md before tuning: history from 2018, tuning 2020–2024, validation 2025, test from 2026 week 14. Log loss is the primary metric, with week-clustered bootstrap intervals.
- 7 December 2026. Attempts model replaces the equal-weight QB/defence average as the app's estimate. Settings chosen on tuning only by grid search (tune_model.py): kq 3200, kd 2400, ka 8, decay 0.3 per season, g 0.01. The heavy QB shrinkage means individual QB interception rates carry little stable signal; most of the gain comes from expected volume, game script and defence.

- 24 November 2026. A schedule ID match is labelled schedule-matched. Inference requires exactly one qualifying QB, an available schedule QB ID and one unambiguous completed regular-season team-game. Multiple candidates remain unresolved. Coverage counts schedule team-games and separates missing QB rows from ID mismatches.
- 24 November 2026. Exact duplicate player rows are deduplicated. Conflicting appearance keys and invalid interception counts reject the source rather than inflate counts or assign false zero outcomes. Schedule ambiguity suppresses classification for the affected team-week.
- 24 November 2026. The league benchmark pools earlier selected season-weeks and starts scoring at the first week with at least 100 prior appearances. The 50% benchmark is scored on the same outcomes. The retrospective starter sample uses completed-game schedule data. Source publication timing, late corrections and pregame starter knowledge are outside this evaluation.
- 24 November 2026. Fixture status uses Eastern kickoff and completed scores separately. An elapsed kickoff with missing scores is shown as final score pending. Retrieval time measures when the app fetched the schedule.

## Test results

- 8 December 2026 (issue #24, after merging `main` with UK times, one-decimal percentages, labels, explainer link, compact view and the #34 import fix). Local Python 3.13, Streamlit 1.68.0: `python -m unittest discover -s tests -v` ran 92 tests, all OK; after merging main again (issue #23, odds credits) it ran 102 tests, all OK.
- 8 December 2026 (live ImportError fix). Local Python 3.13, Streamlit 1.68.0: `python -m unittest discover -s tests -v` ran 87 tests, all OK. On the previous `app.py` the new stale-module test fails with `cannot import name 'uk_kickoffs' from 'weekly'`, the same error as the live app.
- 8 December 2026 (issue #25). Local Python 3.13, Streamlit 1.68.0: `python -m unittest discover -s tests -v` ran 84 tests, all OK. A headless Streamlit AppTest render showed the "Compact view" toggle on by default with the four compact columns, and 16 columns after switching it off.
- 8 December 2026 (issue #21, after merging `main` with #18, #19, #20 and #22). Local Python 3.13: `python -m unittest discover -s tests -v` ran 74 tests, all OK. Tests from #19 and #20 now expect one-decimal percentages.
- 7 December 2026 (issue #23, after Codex fix). Local Python 3.13: `python -m unittest discover -s tests -v` ran 63 tests, all OK; after merging main (issues #20 and #22) it ran 70 tests, all OK; after merging main again (issue #18) it ran 77 tests, all OK; after merging main (issue #19) it ran 81 tests, all OK; on 8 December 2026, after merging main (UK times, one-decimal percentages, labels, explainer link, compact view and the #34 import fix) it ran 97 tests, all OK (Streamlit 1.68.0).
- 7 December 2026 (issue #24). Local Python 3.13: `python -m unittest discover -s tests -v` ran 57 tests, all OK; after merging main (issues #22, #20, #18 and the "Odds due Thursday" change in #32) it ran 75 tests, all OK.
- 7 December 2026 (issue #19). Local Python 3.13, Streamlit 1.68.0: `python -m unittest discover -s tests -v` ran 57 tests, all OK (59 after merging main for issue #22, 64 after merging main for issue #20, and 71 after merging main for issue #18, all OK). A headless Streamlit render of a mixed table showed "Odds due Thursday" and dashes, with no "None" in market columns.
- 7 December 2026 (issue #18). Local Python 3.13: `python -m unittest discover -s tests -v` ran 60 tests, all OK; after merging `main` (issue #22), 62 tests, all OK; after merging `main` (issue #20), 67 tests, all OK.
- 7 December 2026 (issue #20). Local Python 3.13: `python -m unittest discover -s tests -v` ran 58 tests, all OK; after merging main (issue #22) it ran 60 tests, all OK.
- 7 December 2026 (issue #22). Local Python 3.13: `python -m unittest discover -s tests -v` ran 55 tests, all OK.
- 7 December 2026 (issue #21). Local Python 3.13, Streamlit 1.68.0: `python -m unittest discover -s tests -v` ran 56 tests, all OK.
- 7 December 2026 (issue #16). Local Python 3.13: `python -m unittest discover -s tests -v` ran 53 tests, all OK.
- 7 December 2026 (issue #13). Local Python 3.13: `python -m unittest discover -s tests -v` ran 50 tests, all OK.
- Initial GitHub Actions run [45304410819](https://github.com/louiepatch1/nfl-interception-lab/actions/runs/45304410819) installed dependencies and passed compilation and dependency checks. Unittest failed because Streamlit resolved the app path against the tests directory.
- Local Python 3.12, Streamlit 1.67.0, pandas 2.3.3 and PyArrow 26.0.1. Compilation, dependency check and nine offline tests pass.
- A local run loaded the upstream schedule and player feeds and rendered all five tabs. The hosted deployment remains unverified because of the access-or-not-found response.

## Historical reproduction

Run `python audit_history.py 2023 2024 2025 2026` from the checkout. To rerun using previously downloaded inputs, supply `--snapshot PATH` with `games.csv` and a `YEAR.parquet` for each selected season.

Snapshot retrieved from the nflverse releases on 24 November 2026. It contained 1,956 completed team-games and 1,905 schedule matches. All 51 discrepancies were ID mismatches, with 48 sole candidates and three games with two candidates.

| Cohort | Appearances | Held out | Brier | Constant 50% Brier |
|---|---:|---:|---:|---:|
| All appearances | 2,257 | 2,150 | 0.248484 | 0.250000 |
| Schedule-matched | 1,905 | 1,777 | 0.250336 | 0.250000 |
| Schedule-matched + inferred | 1,953 | 1,825 | 0.250370 | 0.250000 |

Each cohort uses its own outcome rows and warm-up window. The table reproduces descriptive results. It cannot establish that one cohort or estimator is better than another on common outcomes. The schedule-matched baseline did not beat a constant 50% on this sample.

| Input | SHA-256 |
|---|---|
| games.csv | 167b5077fb4426b0972f25f43cb1c1206215c5dd87aded8f0c5755007f7ed2cd |
| 2023.parquet | ac776fbd7c9fefdb4069b72304f4c5fa05ae417acd49f6e4e27be14b9d7a4bbc |
| 2024.parquet | 847569d194ca3d96b5efcf91e6eac5e18780fc47568a713fd545a82d29d155c1 |
| 2025.parquet | 2a461becaa9adb3c93a3074a3a31f1e960162a50163371a2d34e28393b5fff10 |
| 2026.parquet | 22e44090c9f32a9f3de18bda3e43bfa318cf553857d489d50b4e0b23b475681b |

## Follow-up on 24 November 2026

- Pull request [#1](https://github.com/louiepatch1/nfl-interception-lab/pull/1) merged with [passing main CI](https://github.com/louiepatch1/nfl-interception-lab/actions/runs/45305672530).
- Weekly fixtures now render when player ingestion fails, the selected cohort is empty or no historical seasons are selected. Offline regression tests exercise the player-source failure and starter-filter rerun.
- The nflverse source audit runs Wednesdays at 12:37 UTC and can be run on demand from GitHub Actions. It records historical coverage and baseline scores. From January through August it audits through the prior season to avoid requiring a new regular-season player file before September. Source freshness thresholds and trend alerts remain backlog items.
- The Streamlit workspace presented a sign-in screen. Deployment recovery requires access to the Streamlit account that owns the app.

## Shared-outcome baseline comparison

The Research tab and automated audit now score each training cohort on the same schedule-matched QB appearances. Training uses strictly earlier season-weeks. A week is eligible only after every cohort has at least 100 earlier appearances. Results are reported overall and by evaluation season.

The recorded 2023–2026 snapshot yielded 1,777 shared evaluation appearances. Brier scores were 0.250755 for all-appearance training, 0.250336 for schedule-matched training, 0.250305 for schedule-matched plus inferred training, and 0.250000 for a constant 50%. These differences are descriptive. Dependence-aware uncertainty, point-in-time input availability and an untouched final holdout remain open before individual QB probability validation.

Local validation passed 11 offline tests and reproduced the shared-outcome results from the recorded nflverse inputs. The test suite includes an out-of-order synthetic example that checks same-week exclusion, common targets and the shared warm-up requirement.

## Product sprint on 24 November 2026

| Product requirement | Sprint delivery | Remaining gap |
|---|---|---|
| Open the app each week and see the slate | New default This week view with all future regular-season and playoff kickoffs published with times, and a selectable matchup | Schedule may omit future kickoff times or playoff participants |
| Starting quarterbacks and matchup statistics | Both teams show a schedule-listed candidate when present, otherwise the current season's most recent schedule-matched starter, plus QB and opposition history | Confirmation, injury and depth chart feeds are still needed to validate starter candidates |
| Probability estimates | Conditional experimental QB/defence probabilities for candidates with history and earlier-week data | Point-in-time source snapshots and a true untouched holdout |
| Historical performance and calibration | Expanding replay, league and constant comparators on identical target rows, season-level scores, and calibration with counts | Quantify dependence-aware uncertainty |
| Market comparisons | CSV upload for paired 0.5 interception prices, eligible ID download, pre-kickoff matching, proportional de-vig and same-outcome Brier by sportsbook | Obtain an authorised, timestamped two-sided odds dataset and verify settlement and coverage |

The model gives equal weight to QB and opposition defensive frequencies after smoothing toward the earlier league rate with 20 and 40 equivalent starts. Each replay week uses only earlier weeks, with 100 earlier schedule-matched appearances required. Estimates assume the named QB starts and attempts a pass. Starter candidates are not part of the historical replay. The default recent history selection is three seasons.

On the recorded 2023–2026 snapshot, the model scored 0.249490 across 1,777 held-out starts, compared with 0.250336 for the expanding league probability and 0.250000 for a constant 50%. The 2026 rows scored 0.250192, 0.250308 and 0.250000 respectively. These small differences are inconclusive. The snapshot and backfilled starter and outcome data are suitable for historical research, with no guarantee of as-of availability.

Market import tests use synthetic quotes because the repository lacks a verified historical prop dataset. The upload keeps the latest unambiguous strictly pre-kickoff quote per sportsbook and QB-game, and requires ISO 8601 quote times with an explicit offset. The scores describe observed 1+ interception outcomes on matched QB starts. They do not model voids, returns or sportsbook-specific settlement.

Local verification passed 13 unit and dashboard tests and a smoke test against recorded nflverse feeds with 109 upcoming fixtures. The smoke test verified the new entry tab, two matchup rows with probabilities, model research and the odds upload control.

## Sprint on 7 December 2026: attempts model and one-table weekly view

| Requirement | Delivered | Remaining gap |
|---|---|---|
| Statistically grounded probabilities | Attempts model: QB rate per attempt × defence factor × expected attempts × game-script factor, using 2018+ history, the schedule spread and total | Spread/total in the feed are late lines; no pressure, weather or depth-chart inputs |
| Honest validation | Locked protocol, log loss and Brier, week-clustered 95% intervals, by period and season, calibration by band | Untouched test period starts week 14 of 2026 and needs several weeks to mean anything |
| Weekly interface | One table for every QB in the selected week, with starter confidence, P(1+ INT), fair decimal odds, expected attempts and actual results | No injury or depth chart feed; confidence relies on schedule listing and last start |
| Market comparison | Upload now compares against the attempts model | Still no timestamped historical prop odds dataset |

Scores on the nflverse feed retrieved 7 December 2026 (log loss; constant 50% = 0.69315):

| Period | Starts | Attempts model | Previous model | League rate | Attempts model vs 50%, 95% interval |
|---|---:|---:|---:|---:|---|
| Tuning 2020–2024 | 2,639 | 0.68934 | 0.69250 | 0.69343 | −0.0078 to +0.0001 |
| Validation 2025 | 537 | 0.68263 | 0.68857 | 0.69387 | −0.0192 to −0.0008 |
| Inspected 2026 W1–13 | 372 | 0.69465 | 0.68982 | 0.69295 | −0.0090 to +0.0131 |

The validation result favours the model over 50% and both other forecasts. 2026 weeks 1–13 do not, and the gain over 50% is small everywhere: about 1–1.5 percentage points of skill. No market edge is shown. Local verification: 21 offline tests pass; a headless run of the app against the live feeds rendered the 2026 week 14 table (30 QB rows) and the Research scorecard with no exceptions.

Next: starter uncertainty from an injury or depth-chart source, a historical odds dataset, and weekly tracking of the untouched test period.

## Sprint on 7 December 2026 (2): starter chances and odds capture

| Requirement | Delivered | Remaining gap |
|---|---|---|
| Starting QB uncertainty | Injury report, chance of starting and depth-chart fallback in the weekly table; start-rate table and season-by-season check in Research | Reports arrive Wednesday to Friday; benchings and late scratches are only in the base rate |
| Prospective research ledger (PRD FR08) | freeze_forecasts.py appends every upcoming QB forecast with model version, code commit, starter evidence and inputs to data/ledger/forecasts.csv before kickoff, three times a week | Outcome scoring and hypothetical return reporting once enough weeks accrue |
| Market odds for comparison | Scheduled capture of over/under 0.5 interception prices, mapped to nflverse game and player IDs; weekly table shows median no-vig market probability and best over price; Research scores model vs market on finished games | US books only; history starts from the first capture; needs ODDS_API_KEY secret |

Start-rate check, each season scored using only earlier seasons (Brier, lower is better):

| Season | By injury category | One overall rate |
|---|---:|---:|
| 2023 | 0.0728 | 0.1053 |
| 2024 | 0.0613 | 0.0885 |
| 2025 | 0.0592 | 0.0939 |
| 2026 W1–13 | 0.0577 | 0.1040 |

Questionable incumbents started 56% of the time (147 games), Out 0 of 104, Doubtful 0 of 23, not listed 94%. Local verification: 30 offline tests pass; a headless run against live feeds rendered week 14 (no reports yet) and week 13 (Penix and Burrow Questionable at 56%, both started) with no exceptions.

## Sprint on 7 December 2026 (3): prospective record and QB shrinkage

### Should the model trust individual QB interception rates more?
No change. Three independent checks (reproduce with `python qb_signal_study.py`):

1. A QB's interception rate barely carries over to his next season: correlation 0.12 across 176 QB-season pairs with at least 250 attempts in both.
2. Once binomial noise is removed, the true spread of QB skill is small: standard deviation 0.28 percentage points around a 2.0% league rate. That implies a shrinkage of about 2,600 attempts, close to the tuned 3,200.
3. Shrinkage sensitivity (log loss, lower is better):

| QB shrinkage (attempts) | Tuning 2020–24 | Validation 2025 | Inspected 2026 |
|---:|---:|---:|---:|
| 400 | 0.69252 | 0.68162 | 0.69800 |
| 800 | 0.69049 | 0.68133 | 0.69603 |
| 1,600 | 0.68952 | 0.68182 | 0.69500 |
| 3,200 (current) | 0.68934 | 0.68263 | 0.69465 |
| 6,400 | 0.68952 | 0.68338 | 0.69464 |
| QB ignored | 0.69010 | 0.68458 | 0.69491 |

The tuning period picks 3,200. 2025 slightly prefers 800 and 2026 prefers 3,200 or more. The protocol forbids switching on validation results, and the evidence disagrees anyway. There is no sign of bias by QB type. Among QBs with at least 300 earlier attempts, the lowest-rate fifth (up to 1.73% per attempt) was forecast at 49.9% and threw an interception in 49.3% of starts.

### Prospective record
The Research tab now scores the last forecast frozen before kickoff for each QB-game. Outcomes come from nflverse. A QB who did not attempt a pass is void. Scores are shown for the model, the no-vig market on the same games, and 50%. A paper record stakes £1 on every value flag at the best saved pre-kickoff price, with totals, return on stake, a week-clustered 95% interval and the largest drawdown. No real bets are placed. The weekly table now leads with the value check and sorts value rows first.

### Leg scorecard and closing prices
Accas multiply leg edge, so the edge is checked leg by leg first (design: acca value metric write-up in the project, 7 December 2026). The Research tab's Prospective record now adds:

- Blend weight: the w that minimises log loss of w × model + (1 − w) × no-vig market on settled, priced QB-games, with a week-resampled 95% range. w near 0 means the model adds nothing to the market. This w is meant to feed the planned cautious acca value.
- Closing line value: for the first forecast frozen for each QB-game, the median no-vig market at the freeze versus the closing snapshot, signed towards the model; and for value flags, opening best price × closing no-vig probability − 1.
- Closing snapshots: `.github/workflows/closing-odds.yml` runs `capture_odds.py --closing` hourly at :35 during game windows (September to February), fetching only games that start within the next hour and have no closing snapshot yet. Listing events is free, so this costs about one credit per game.
