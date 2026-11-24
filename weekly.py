"""Upcoming slate and retrospective matchup research views."""

import pandas as pd
import streamlit as st

from data import fixture_status
from matchup import evaluate_matchups, market_comparison, matchup_estimates, performance
from research import baseline_calibration

PERCENT = st.column_config.NumberColumn(format="percent")


@st.cache_data(show_spinner=False, ttl=3600)
def validated_matchups(starts):
    return evaluate_matchups(starts)


def render_weekly(schedule, fetched, starts, now):
    st.subheader("Upcoming NFL fixtures")
    if schedule is None:
        st.info("Schedule unavailable.")
        return
    st.caption(f"Schedule retrieved {fetched:%Y-%m-%d %H:%M} UTC. Kickoff times shown in US Eastern.")
    status = fixture_status(schedule, now)
    fixtures = schedule.loc[status.eq("Upcoming") & schedule.game_type.isin(["REG", "POST"])].copy()
    if fixtures.empty:
        st.info("The schedule feed has no future regular-season or playoff kickoffs.")
        return
    fixtures = fixtures.sort_values(["gameday", "gametime", "home_team"])
    fields = ["season", "week", "gameday", "gametime", "away_team", "home_team"]
    slate = fixtures[fields].rename(columns={
        "season": "Season", "week": "Week", "gameday": "Date", "gametime": "Kickoff ET",
        "away_team": "Away", "home_team": "Home",
    })
    st.dataframe(slate, hide_index=True)
    game = fixtures.loc[st.selectbox(
        "Matchup", fixtures.index, format_func=lambda i: (
            f"{fixtures.at[i, 'gameday']} · {fixtures.at[i, 'away_team']} @ {fixtures.at[i, 'home_team']}"
        ),
    )]
    if starts.empty or "opponent_team" not in starts:
        st.info("QB matchup history is unavailable.")
        return
    earlier = starts.season.lt(game.season) | (starts.season.eq(game.season) & starts.week.lt(game.week))
    history = starts.loc[earlier].sort_values(["season", "week"])
    rows = []
    for side, other in [("away", "home"), ("home", "away")]:
        team, opponent = game[f"{side}_team"], game[f"{other}_team"]
        team_starts = history.loc[history.team.eq(team) & history.season.eq(game.season)]
        last = team_starts.iloc[-1] if not team_starts.empty else None
        listed = game.get(f"{side}_qb_id")
        listed_name = game.get(f"{side}_qb_name")
        candidate, name, basis = None, "Unknown", "No current-season starter history"
        if pd.notna(listed) and pd.notna(listed_name):
            candidate, name, basis = listed, listed_name, "Schedule-listed · unconfirmed"
        elif last is not None:
            candidate, name = last.player_id, last.player_display_name
            basis = f"Last schedule-matched starter (W{last.week}) · unconfirmed"
        rows.append({"Team": team, "Opponent": opponent, "QB candidate": name, "Starter evidence": basis,
                     "player_id": candidate, "opponent_team": opponent})
    candidates = pd.DataFrame(rows)
    fields = ["Team", "Opponent", "QB candidate", "Starter evidence"]
    if len(history) >= 100:
        estimates = matchup_estimates(history, candidates)
        estimates["QB INT frequency"] = estimates["QB INT frequency"].where(estimates.player_id.notna())
        estimates["Model"] = estimates.Model.where(estimates["QB starts"].gt(0) & estimates["Defence starts"].gt(0))
        estimates = estimates.rename(columns={"Model": "Experimental P(1+ INT)"})
        fields += ["QB starts", "QB INT frequency", "Defence starts", "Defence INT frequency", "Experimental P(1+ INT)"]
        st.dataframe(estimates[fields], hide_index=True, column_config={
            "QB INT frequency": PERCENT, "Defence INT frequency": PERCENT, "Experimental P(1+ INT)": PERCENT,
        })
        st.caption("The estimate assumes the named QB starts and attempts a pass. Defence frequency is the share of opposing starts with at least one interception.")
        replay = validated_matchups(starts)
        if not replay.empty:
            score = ((replay.Model - replay.one_plus) ** 2).mean()
            st.caption(f"Historical replay on {len(replay):,} matched starts: model Brier {score:.4f}, constant 50% Brier 0.2500. Small score differences are inconclusive. See Research for season-level results and calibration.")
    else:
        st.dataframe(candidates[fields], hide_index=True)
        st.info("Select more historical seasons for matchup statistics and the experimental model.")


def render_model_research(starts, schedule):
    st.subheader("Matchup model performance")
    predictions = validated_matchups(starts) if not starts.empty else pd.DataFrame()
    if predictions.empty:
        st.info("At least 100 earlier schedule-matched starts and opponent identifiers are required.")
        return
    st.caption("The fixed research model averages QB and opposing defence rates, shrunk toward the earlier league rate by 20 and 40 equivalent starts respectively. Each season-week is replayed with earlier weeks only. Historical evaluation uses the QB who actually started. It does not validate the starter-candidate rule or establish a production forecasting edge.")
    scores = performance(predictions)
    st.dataframe(scores, hide_index=True, column_config={"Brier": st.column_config.NumberColumn(format="%.6f")})
    calibration = baseline_calibration(pd.DataFrame({
        "Baseline": predictions.Model, "count": 1, "sum": predictions.one_plus,
    }))
    st.subheader("Matchup model calibration")
    st.dataframe(calibration, hide_index=True, column_config={
        "Mean forecast": PERCENT, "Observed frequency": PERCENT,
    })
    st.subheader("Retrospective market comparison")
    st.caption("Upload paired decimal prices for over and under 0.5 interceptions from the same sportsbook and quote time. Prices are matched to historical starts and scored on identical outcomes after proportional margin removal.")
    header = "game_id,player_id,sportsbook,quoted_at_utc,over_decimal,under_decimal"
    st.download_button("Download odds CSV template", header + "\n", "interception_odds.csv", "text/csv")
    if {"game_id", "player_id"}.issubset(predictions):
        mapping = predictions[["game_id", "player_id", "player_display_name", "season", "week", "team"]]
        st.download_button("Download eligible game and QB IDs", mapping.to_csv(index=False), "eligible_qbs.csv", "text/csv")
    upload = st.file_uploader("Historical odds CSV", type="csv")
    if upload is not None and schedule is None:
        st.info("Schedule data is needed to verify each quote predates kickoff.")
    if upload is not None and schedule is not None:
        try:
            quotes = pd.read_csv(upload, dtype={"game_id": str, "player_id": str, "sportsbook": str})
            matched = market_comparison(quotes, predictions, schedule)
        except (ValueError, KeyError, TypeError) as error:
            st.error(f"Could not compare uploaded odds: {error}")
            return
        if matched.empty:
            st.info("No valid pre-kickoff quotes matched the selected historical outcomes.")
            return
        st.caption(f"{len(matched)} matched quotes from {len(quotes)} input rows. Outcomes quoted by multiple books appear in each book’s comparison.")
        by_book = matched.groupby("sportsbook").agg(
            Quotes=("one_plus", "size"), Market=("Market Brier", "mean"),
            Model=("Model Brier", "mean"), League=("League Brier", "mean"),
        )
        st.dataframe(by_book)
        st.download_button("Download matched comparisons", matched.to_csv(index=False), "market_comparison.csv", "text/csv")
