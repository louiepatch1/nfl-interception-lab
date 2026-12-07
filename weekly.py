"""Weekly slate and model research views."""

import pandas as pd
import streamlit as st

from data import fixture_status
from matchup import evaluate_matchups, market_comparison
from model import CONFIG, MIN_HISTORY, calibration, fair_decimal_odds, log_loss, predict, replay, scorecard

PERCENT = st.column_config.NumberColumn(format="percent")


@st.cache_data(show_spinner="Replaying the model week by week…", ttl=3600)
def validated_predictions(starts):
    """Attempts-model replay with the previous model and league rate on the same starts."""
    scored = replay(starts)
    if scored.empty:
        return scored
    previous = evaluate_matchups(starts)
    if not previous.empty:
        scored = scored.merge(
            previous[["season", "week", "player_id", "Model"]].rename(columns={"Model": "Previous model"}),
            on=["season", "week", "player_id"], how="left",
        )
    return scored.rename(columns={"Probability": "Attempts model"})


def starter_candidate(game, side, history):
    """Pick a QB for one side of a fixture and say how sure we are."""
    team = game[f"{side}_team"]
    current = history.loc[history.team.eq(team) & history.season.eq(game.season)]
    last = current.iloc[-1] if not current.empty else None
    listed_id, listed_name = game.get(f"{side}_qb_id"), game.get(f"{side}_qb_name")
    listed = pd.notna(listed_id) and pd.notna(listed_name)
    if listed and last is not None and last.player_id == listed_id:
        return listed_id, listed_name, "High", f"Listed in schedule and started last game (W{last.week})"
    if listed and last is not None:
        return listed_id, listed_name, "Medium", f"Listed in schedule; {last.player_display_name} started W{last.week}"
    if listed:
        return listed_id, listed_name, "Medium", "Listed in schedule; no earlier start this season"
    if last is not None:
        gap = game.week - last.week
        note = f"Last starter (W{last.week}); not yet listed in schedule"
        return last.player_id, last.player_display_name, "Low" if gap <= 2 else "Very low", note
    return None, "Unknown", "None", "No start this season and not listed"


def weekly_table(games, starts):
    """One row per team in the selected games with the attempts-model estimate."""
    rows = []
    for _, game in games.iterrows():
        earlier = starts.season.lt(game.season) | (starts.season.eq(game.season) & starts.week.lt(game.week))
        history = starts.loc[earlier].sort_values(["season", "week"])
        spread = pd.to_numeric(game.get("spread_line"), errors="coerce")
        total = pd.to_numeric(game.get("total_line"), errors="coerce")
        for side, other, sign in (("away", "home", -1), ("home", "away", 1)):
            player_id, name, confidence, evidence = starter_candidate(game, side, history)
            row = {
                "Kickoff": f"{game.gameday} {game.gametime if pd.notna(game.get('gametime')) else ''}".strip(),
                "Game": f"{game.away_team} @ {game.home_team}", "Team": game[f"{side}_team"],
                "Opponent": game[f"{other}_team"], "QB": name, "Starter confidence": confidence,
                "Starter evidence": evidence, "player_id": player_id, "opponent_team": game[f"{other}_team"],
                "team_margin": sign * spread if pd.notna(spread) else None,
                "total_line": total if pd.notna(total) else None,
                "QB starts": int(history.player_id.eq(player_id).sum()) if player_id is not None else 0,
                "Status": game.get("Status", ""),
            }
            actual = starts.loc[starts.season.eq(game.season) & starts.week.eq(game.week) & starts.team.eq(game[f"{side}_team"])]
            if len(actual) == 1:
                row["Actual starter"] = actual.player_display_name.iloc[0]
                row["Actual INTs"] = int(actual.interceptions.iloc[0])
            if player_id is not None and len(history) >= MIN_HISTORY:
                estimate = predict(history, pd.DataFrame([row]).astype({"team_margin": float, "total_line": float}),
                                   game.season, CONFIG).iloc[0]
                row.update({
                    "Expected attempts": estimate["Expected attempts"],
                    "QB INT per 100 attempts": 100 * estimate["QB INT per attempt"],
                    "Defence factor": estimate["Defence factor"],
                    "P(1+ INT)": estimate.Probability,
                })
            rows.append(row)
    table = pd.DataFrame(rows)
    if "P(1+ INT)" in table:
        table["Fair odds (decimal)"] = fair_decimal_odds(table["P(1+ INT)"])
    return table.rename(columns={"team_margin": "Expected margin", "total_line": "Game total"})


def render_weekly(schedule, fetched, starts, now, predictions=None):
    st.subheader("This week's quarterbacks")
    if schedule is None:
        st.info("Schedule unavailable.")
        return
    st.caption(f"Schedule retrieved {fetched:%Y-%m-%d %H:%M} UTC. Kickoff times are US Eastern.")
    status = fixture_status(schedule, now)
    games = schedule.assign(Status=status).loc[schedule.game_type.isin(["REG", "POST"])]
    upcoming = games.loc[games.Status.eq("Upcoming")]
    if upcoming.empty:
        st.info("The schedule feed has no future regular-season or playoff kickoffs.")
        return
    season = int(upcoming.season.min())
    weeks = sorted(games.loc[games.season.eq(season), "week"].unique())
    share = games.loc[games.season.eq(season)].groupby("week").Status.apply(lambda x: x.eq("Upcoming").mean())
    first = int(share.loc[share.ge(0.5)].index.min()) if share.ge(0.5).any() else int(upcoming.week.min())
    week = st.selectbox("Week", weeks, index=weeks.index(first), format_func=lambda w: f"{season} week {w}")
    selected = games.loc[games.season.eq(season) & games.week.eq(week)].sort_values(["gameday", "gametime", "home_team"])
    if starts.empty or "opponent_team" not in starts:
        st.dataframe(selected[["gameday", "gametime", "away_team", "home_team", "Status"]], hide_index=True)
        st.info("Quarterback history is unavailable, so no estimates can be shown.")
        return
    table = weekly_table(selected, starts)
    shown = [c for c in ["Kickoff", "Game", "Team", "QB", "Starter confidence", "P(1+ INT)", "Fair odds (decimal)",
                         "Expected attempts", "Expected margin", "Game total", "QB INT per 100 attempts",
                         "Defence factor", "QB starts", "Starter evidence", "Status", "Actual starter", "Actual INTs"] if c in table]
    st.dataframe(table[shown], hide_index=True, width="stretch", column_config={
        "P(1+ INT)": PERCENT,
        "Fair odds (decimal)": st.column_config.NumberColumn(format="%.2f"),
        "Expected attempts": st.column_config.NumberColumn(format="%.1f"),
        "Expected margin": st.column_config.NumberColumn(format="%+.1f", help="Points the team is expected to win by (negative = underdog), from the schedule's betting line."),
        "QB INT per 100 attempts": st.column_config.NumberColumn(format="%.2f", help="QB's rate, heavily pulled toward the league rate."),
        "Defence factor": st.column_config.NumberColumn(format="%.2f", help="Above 1 means this defence intercepts more often than average."),
    })
    st.caption(
        "P(1+ INT) assumes the named QB starts. Fair odds = 1 ÷ probability, with no bookmaker margin. "
        "A bookmaker price above the fair odds only means the model rates it higher than the book; "
        "it is not evidence of an edge until the model has a track record on unseen weeks. Research only."
    )
    if predictions is not None and not predictions.empty:
        clean = predictions.loc[predictions.Period.isin(["Validation", "Test"])]
        if not clean.empty:
            card = scorecard(clean.assign(Period="Validation"), ["Attempts model"])
            gap = card.loc[card.Forecast.eq("Attempts model")].iloc[0]
            st.caption(
                f"Track record on {len(clean):,} starts the model was not tuned on: log loss {gap['Log loss']:.4f} "
                f"versus 0.6931 for always saying 50% (95% interval for the gap {gap['95% interval low']:+.4f} to "
                f"{gap['95% interval high']:+.4f}). See Research for every period, including the weaker 2026 results."
            )


def render_model_research(starts, schedule, predictions=None):
    st.subheader("Attempts model: how well it has forecast")
    if predictions is None:
        predictions = validated_predictions(starts) if not starts.empty else pd.DataFrame()
    if predictions.empty:
        st.info(f"At least {MIN_HISTORY} earlier schedule-matched starts with opponents are required.")
        return
    st.markdown(
        "Expected interceptions = QB's rate per throw × opposing defence factor × expected throws × game-script "
        "factor. Expected throws come from the betting spread and game total plus the QB's own recent volume. "
        "Every week is predicted using earlier weeks only. Settings were chosen on 2020–2024; 2025 is the "
        "validation season; week 14 of 2026 onward is the untouched test. See EVALUATION_PROTOCOL.md."
    )
    forecasts = [c for c in ["Attempts model", "Previous model", "League"] if c in predictions]
    scored = predictions.dropna(subset=forecasts)
    card = scorecard(scored, forecasts)
    st.dataframe(card, hide_index=True, column_config={
        "Log loss": st.column_config.NumberColumn(format="%.5f"), "Brier": st.column_config.NumberColumn(format="%.5f"),
        "Log loss vs 50%": st.column_config.NumberColumn(format="%+.5f"),
        "95% interval low": st.column_config.NumberColumn(format="%+.5f"),
        "95% interval high": st.column_config.NumberColumn(format="%+.5f"),
    })
    st.caption(
        "Lower is better. Always saying 50% scores 0.69315 log loss and 0.25 Brier. A negative gap means the forecast "
        "beat 50%; the 95% interval resamples whole weeks. If the interval crosses zero, the gain could be luck. "
        "Replays use the QB who actually started and the schedule's late betting line, so live use is a little harder."
    )
    period = st.radio("Calibration period", [p for p in ["Tuning", "Validation", "Inspected 2026", "Test"]
                                             if p in set(scored.Period)], horizontal=True)
    sample = scored.loc[scored.Period.eq(period)]
    table = calibration(sample.one_plus, sample["Attempts model"])
    st.dataframe(table, hide_index=True, column_config={"Forecast": PERCENT, "Observed": PERCENT})
    st.line_chart(table.set_index("Forecast band")[["Forecast", "Observed"]] * 100)
    st.caption("Well calibrated forecasts have Observed close to Forecast in every band. Small bands are noisy.")
    by_season = pd.DataFrame({c: scored.assign(_l=log_loss(scored.one_plus, scored[c])).groupby("season")._l.mean()
                              for c in forecasts + ["Constant 50%"] if c != "Constant 50%"})
    by_season["Constant 50%"] = 0.69315
    by_season.insert(0, "Starts", scored.groupby("season").size())
    st.subheader("Log loss by season")
    st.dataframe(by_season.reset_index(), hide_index=True)

    st.subheader("Retrospective market comparison")
    st.caption("Upload paired decimal prices for over and under 0.5 interceptions from the same sportsbook and quote time. Prices are matched to historical starts and scored on identical outcomes after proportional margin removal. 'Model' is the attempts model.")
    header = "game_id,player_id,sportsbook,quoted_at_utc,over_decimal,under_decimal"
    st.download_button("Download odds CSV template", header + "\n", "interception_odds.csv", "text/csv")
    market_ready = scored.rename(columns={"Attempts model": "Model"})
    if {"game_id", "player_id"}.issubset(market_ready):
        mapping = market_ready[["game_id", "player_id", "player_display_name", "season", "week", "team"]]
        st.download_button("Download eligible game and QB IDs", mapping.to_csv(index=False), "eligible_qbs.csv", "text/csv")
    upload = st.file_uploader("Historical odds CSV", type="csv")
    if upload is not None and schedule is None:
        st.info("Schedule data is needed to verify each quote predates kickoff.")
    if upload is not None and schedule is not None:
        try:
            quotes = pd.read_csv(upload, dtype={"game_id": str, "player_id": str, "sportsbook": str})
            matched = market_comparison(quotes, market_ready, schedule)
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
