# NFL Interception Lab — development handover

## Purpose
Build a reliable NFL quarterback interception research dashboard, with historical analysis, upcoming fixture context, calibrated historical probability research and retrospective market comparisons. Do not present betting recommendations or guarantee profitability.

## Existing assets
- Repository: louiepatch1/nfl-interception-lab
- Deployment: https://nfl-interception-lab.streamlit.app/
- Python, pandas, Streamlit; nflverse weekly player parquet and schedules CSV.
- Existing tabs: Overview, QB explorer, Defence explorer, Weekly fixtures, Research.

## Data and research decisions
- Regular season QB appearances with positive passing attempts.
- Join schedule team/week/season and QB IDs; schedule-matched starters are not independently verified.
- Preserve all appearances, schedule-matched starters, and inferred-inclusive cohorts.
- Sole qualifying QB with mismatching schedule ID may be inferred, never silently verified; multiple candidates unresolved.
- Previous reported audit: 1905 matched of 1956 completed team games, 51 discrepancies. Prior chat reported 48 single candidates and 3 multiple candidates; independently verify against CSV/source before relying on counts.
- Previous reported chronological league baseline Brier score 0.2503 on 1777 observations; independently reproduce.
- Avoid future leakage: only use information available before each historical evaluation cutoff. Preserve chronological holdouts, calibration, uncertainty, sample sizes and baseline comparisons.

## Current engineering state
- app.py contains dashboard and research logic.
- .github/workflows/checks.yml configured for syntax, dependency and unittest checks.
- tests/test_dashboard.py synthetic smoke test added.
- CI execution and live deployment of latest commits not verified. Start by inspecting actual files and CI results; do not assume previous commits work.

## Development sequence
1. Verify CI and repair runtime errors. Add robust offline fixtures and regression tests.
2. Separate data ingestion, reconciliation, statistical calculations and UI. Validate schemas, duplicates, missingness, schedule coverage and source freshness.
3. Reproduce historical results; compare cohorts and chronological baselines. Document limitations.
4. Improve upcoming fixture interface with source timestamps, QB uncertainty and historical descriptive context.
5. Add retrospective calibration and market-data comparison research if lawful data is available. No automated wagering or bet/no-bet advice.
6. Improve dashboard UX, documentation and deployment checks.

## Working mandate
User approved batching development changes without asking for every commit. Inspect, implement, test, fix, commit, repeat within task scope. Prefer small reversible commits and branches/PRs for risky changes. Do not buy services, expose credentials, place bets or make destructive changes. Ask only for meaningful blockers, paid data or major scope changes. Record actual test outcomes, unresolved issues and next actions in repository documentation. Never claim a test passed or deployment succeeded without evidence. Work sessions are bounded; leave a resumable checkpoint.

## Current development record

See [DEVELOPMENT.md](DEVELOPMENT.md) for the backlog, decisions, verified results and continuation status.
