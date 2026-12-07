# NFL Interception Lab

A Streamlit dashboard for historical quarterback interceptions, weekly NFL fixtures and retrospective probability research.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m unittest discover -s tests -v
python audit_history.py 2018 2019 2020 2021 2022 2023 2024 2025 2026
python tune_model.py   # re-runs the 2020-2024 settings search only
```

The dashboard and audit use [nflverse](https://github.com/nflverse/nflverse-data/releases). The unit tests run offline. See the [handover](PROJECT_HANDOVER.md) for project scope and the [development log](DEVELOPMENT.md) for the current backlog, test results and research decisions.

Open **This week** for every QB in the week's games: starter confidence, probability of 1+ interception, fair decimal odds, expected pass attempts, the betting spread and total, and actual results once games finish. The model and how it is tested are described in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md). Open **Research** for the historical replay, calibration and retrospective odds upload. The odds template is for paired over/under 0.5 interception decimal prices and uses the game and QB IDs available from the Research tab.

## How autopilot works

When LP adds the `ready` label to an issue, a Claude Code routine picks it up, swaps the label for `in-progress` and builds only what the issue's acceptance criteria ask for on a new `claude/issue-<number>` branch. Claude runs the full test suite and opens a pull request only after every test passes, linking the issue so it closes when the change is merged. GitHub Actions then runs the same checks on the pull request, and Codex reviews the change against the rules in `AGENTS.md`. Claude fixes review comments that are right, and replies with evidence to ones it thinks are wrong, leaving those conversations open for LP. If problems remain after two rounds of fixes, or the checks fail twice for the same reason, Claude adds the `needs-human` label and stops. Once the checks are green, Codex has responded to the latest commit and no conversation is open, Claude turns on auto-merge, and GitHub squash-merges the pull request into `main`, which Streamlit Community Cloud then redeploys. Pull requests labelled `high-risk` (changes to the statistics, data sources or libraries) are never merged automatically: Claude comments that they are ready and LP merges them by hand. To pause autopilot, just leave the `ready` label off new issues, because nothing starts without it. To stop a pull request that is already open, turn off auto-merge on its page or close it, and to pause everything, turn off the routine in Claude Code on the web.

## Odds capture

`.github/workflows/odds-capture.yml` runs `capture_odds.py` on Thursday, Sunday and Monday to save QB interception over/under prices from US sportsbooks via [The Odds API](https://the-odds-api.com) into `data/odds/interception_odds.csv`. It needs a repository secret `ODDS_API_KEY` (the free plan's 500 monthly credits cover about 30 games a week). The app reads the file to show market probabilities and to score the model against the market once games finish.

The capture jobs save new forecasts and odds to the `data` branch, not `main`, so that `main` can be protected and only change through reviewed pull requests. The app reads the newest copies from the `data` branch (`datastore.py`) and falls back to the copies in `main` if GitHub cannot be reached.

## Hosting

The app is hosted on Streamlit Community Cloud from `main` (`app.py`). As a fallback, `.github/workflows/deploy-hf.yml` can be run by hand to copy the app to a Hugging Face Docker Space (`https://huggingface.co/spaces/<hf-username>/nfl-interception-lab`). It needs a GitHub secret `HF_TOKEN` with write permission, and Hugging Face now requires a PRO plan for Docker Spaces. The same `Dockerfile` runs anywhere Docker does:

```sh
docker build -t nfl-lab . && docker run -p 8501:8501 nfl-lab
```
