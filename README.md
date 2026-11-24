# NFL Interception Lab

A Streamlit dashboard for historical quarterback interceptions, weekly NFL fixtures and retrospective probability research.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m unittest discover -s tests -v
python audit_history.py 2023 2024 2025 2026
```

The dashboard and audit use [nflverse](https://github.com/nflverse/nflverse-data/releases). The unit tests run offline. See the [handover](PROJECT_HANDOVER.md) for project scope and the [development log](DEVELOPMENT.md) for the current backlog, test results and research decisions.

Open **This week** for upcoming fixtures, starter evidence and matchup estimates. Open **Research** for the historical replay, calibration and retrospective odds upload. The odds template is for paired over/under 0.5 interception decimal prices and uses the game and QB IDs available from the Research tab.
