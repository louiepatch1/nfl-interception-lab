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

## Hosting

The app runs on Hugging Face Spaces as a Docker Space (free CPU tier). `.github/workflows/deploy-hf.yml` copies the app to `https://huggingface.co/spaces/<hf-username>/nfl-interception-lab` on every push to `main`, creating the Space the first time. It needs one GitHub repository secret, `HF_TOKEN`, holding a Hugging Face access token with write permission. Without the secret the workflow does nothing. The same `Dockerfile` runs anywhere Docker does:

```sh
docker build -t nfl-lab . && docker run -p 8501:8501 nfl-lab
```
