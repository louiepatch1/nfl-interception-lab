"""Weekly slate and model research views."""

import pandas as pd
import streamlit as st

from data import fixture_status
from starters import injury_category, start_rates, validate_start_rates
from matchup import evaluate_matchups, market_comparison
from odds import FREE_CREDITS, kickoff_times, load_credits, market_view
from paper import (VALUE_THRESHOLD, blend_weight, first_forecasts, forecast_scores, latest_forecasts, load_ledger,
                   movement_summary, paper_bets, paper_summary, price_movement,
                   settle, value_check)
from model import CONFIG, MIN_HISTORY, calibration, fair_decimal_odds, log_loss, predict, replay, scorecard

PERCENT_FORMAT = "%.1f%%"
PERCENT = st.column_config.NumberColumn(format=PERCENT_FORMAT)


def percent_column(help=None):
    """Column config that shows a percentage to one decimal place, e.g. 93.9%."""
    return st.column_config.NumberColumn(format=PERCENT_FORMAT, help=help)


def as_percent(frame, columns):
    """Display copy with 0-1 shares scaled to percentage points for the one-decimal format.

    Only the copy shown on screen changes: the original frame is untouched and nothing is rounded.
    """
    shown = frame.copy()
    for column in columns:
        if column in shown:
            shown[column] = shown[column] * 100
    return shown


WHY_COLUMNS = ["QB INTs in history", "QB attempts in history", "QB weighted INTs", "QB weighted attempts",
               "QB raw INT per attempt", "League INT per attempt", "Shrinkage attempts", "QB INT per attempt",
               "Defence factor", "Game-script factor", "Expected attempts", "Expected INTs"]


def why_this_number(row):
    """Plain-English steps showing how one QB's P(1+ INT) was built, or None if there is no estimate."""
    if pd.isna(row.get("P(1+ INT)")) or pd.isna(row.get("why: Expected INTs")):
        return None
    why = {key: row[f"why: {key}"] for key in WHY_COLUMNS}
    raw = why["QB raw INT per attempt"]
    raw_text = "no attempts yet, so no rate of his own" if pd.isna(raw) else f"{100 * raw:.3f} per 100 attempts"
    margin = row.get("Expected margin")
    margin_text = "no betting line, so treated as an even game" if pd.isna(margin) else (
        f"expected margin {margin:+.1f} points ({'underdog' if margin < 0 else 'favourite' if margin > 0 else 'even game'})")
    rate, defence, attempts, script = (why["QB INT per attempt"], why["Defence factor"],
                                       why["Expected attempts"], why["Game-script factor"])
    return [
        f"**1. His history:** {why['QB INTs in history']:.0f} interceptions on {why['QB attempts in history']:,.0f} "
        f"pass attempts in the starts used. Older seasons count for less, so the model sees "
        f"{why['QB weighted INTs']:.1f} interceptions on {why['QB weighted attempts']:,.0f} weighted attempts.",
        f"**2. His rate:** raw {raw_text}; league {100 * why['League INT per attempt']:.3f} per 100; after pulling "
        f"toward the league average {100 * rate:.3f} per 100. It is pulled in as if he had thrown "
        f"{why['Shrinkage attempts']:,.0f} extra attempts at the league rate, because interceptions are rare and a "
        "few hundred attempts cannot separate skill from luck.",
        f"**3. Defence factor:** {defence:.3f} for {row.get('Opponent', 'the opponent')} "
        "(above 1 = this defence intercepts more than average).",
        f"**4. Game-script factor:** {script:.3f} — {margin_text}. Underdogs tend to throw more and take more risks.",
        f"**5. Expected pass attempts:** {attempts:.1f}.",
        f"**6. Put together:** expected interceptions = {100 * rate:.3f}/100 × {defence:.3f} × {attempts:.1f} × "
        f"{script:.3f} = {why['Expected INTs']:.3f}. P(1+ INT) = 1 − e^(−{why['Expected INTs']:.3f}) = "
        f"{row['P(1+ INT)']:.1%}.",
    ]


def render_why(table):
    """QB picker and a "Why this number?" expander for the This week table."""
    if table.empty or "QB" not in table:
        return
    labels = {i: f"{row.QB} ({row.Team} v {row.Opponent})" for i, row in table.iterrows()}
    choice = st.selectbox("Explain a QB's number", list(labels), format_func=labels.get, key="why_qb")
    with st.expander("Why this number?"):
        steps = why_this_number(table.loc[choice]) if choice in table.index else None
        if steps is None:
            st.info("No estimate for this QB: there is no named starter or not enough earlier history to build one.")
        else:
            st.markdown("\n\n".join(steps))


NO_REPORT_LABEL = "No report yet (typical rate used)"
START_CHANCE_HELP = "Before injury reports come out, this is the typical rate for a starter who isn't on the report."


def injury_report_label(status):
    """Label shown in the Injury report column; says when the typical rate stands in for a missing report."""
    return NO_REPORT_LABEL if status == "No report yet" else status


def market_text_column(**kwargs):
    """Market numbers are shown as right-aligned text so an empty cell can show a dash, not "None"."""
    return st.column_config.TextColumn(alignment="right", **kwargs)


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


def starter_candidate(game, side, history, injuries=None, depth=None, rates=None):
    """Pick a QB for one side of a fixture, with injury status and the chance he starts.

    Order: schedule-listed QB; else last starter unless ruled Out or Doubtful; else the highest-ranked
    depth-chart QB who is not ruled out. The chance of starting comes from how often incumbents with
    the same injury designation started in earlier seasons.
    """
    team = game[f"{side}_team"]
    current = history.loc[history.team.eq(team) & history.season.eq(game.season)]
    last = current.iloc[-1] if not current.empty else None
    listed_id, listed_name = game.get(f"{side}_qb_id"), game.get(f"{side}_qb_name")
    listed = pd.notna(listed_id) and pd.notna(listed_name)
    week_report = pd.DataFrame(columns=["team", "gsis_id", "report_status", "practice_status"])
    if injuries is not None and not injuries.empty:
        week_report = injuries.loc[injuries.season.eq(game.season) & injuries.week.eq(game.week)]
    has_report = not week_report.empty
    report = week_report.loc[week_report.team.eq(team)]

    def status_of(player_id):
        if not has_report:
            return "No report yet"
        row = report.loc[report.gsis_id.eq(player_id)]
        if row.empty:
            return "Not listed"
        return injury_category(row.report_status.iloc[0], row.practice_status.iloc[0] if "practice_status" in row else None)

    def chance(category):
        if rates is None:
            return None
        if category == "No report yet":
            return rates.get("Not listed")
        return rates.get(category)

    incumbent_status = status_of(last.player_id) if last is not None else None
    if listed:
        if last is not None and last.player_id == listed_id:
            return listed_id, listed_name, incumbent_status, chance(incumbent_status), f"Listed in schedule and started last game (W{last.week})"
        note = f"Listed in schedule; {last.player_display_name} started W{last.week}" if last is not None else "Listed in schedule; no earlier start this season"
        return listed_id, listed_name, status_of(listed_id), None, note
    if last is not None and incumbent_status not in ("Out", "Doubtful"):
        return last.player_id, last.player_display_name, incumbent_status, chance(incumbent_status), f"Started last game (W{last.week}); not yet listed in schedule"
    if depth is not None and not depth.empty:
        options = depth.loc[depth.team.eq(team)].sort_values("pos_rank")
        if last is not None:
            options = options.loc[options.gsis_id.ne(last.player_id)]
        for option in options.itertuples():
            status = status_of(option.gsis_id)
            if status not in ("Out", "Doubtful"):
                backup = 1 - chance(incumbent_status) if last is not None and chance(incumbent_status) is not None else None
                why = f"{last.player_display_name} is {incumbent_status}; " if last is not None else ""
                return option.gsis_id, option.player_name, status, backup, why + f"depth chart QB{option.pos_rank}"
    return None, "Unknown", None, None, "No start this season, not listed and no depth chart"


def uk_kickoff(gameday, gametime):
    """Kickoff in UK time, e.g. "Sun 14 Dec 18:00". The schedule gives US Eastern date and time.

    Display only: the before-kickoff cut-offs use kickoff_times() in odds.py, which is unchanged.
    """
    day = pd.to_datetime(gameday, errors="coerce") if isinstance(gameday, str) else pd.NaT
    if pd.isna(day):
        return ""
    if not isinstance(gametime, str) or not gametime.strip():
        return f"{day:%a} {day.day} {day:%b}"
    eastern = pd.to_datetime(f"{day:%Y-%m-%d} {gametime.strip()}", errors="coerce")
    if pd.notna(eastern):
        eastern = eastern.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    if pd.isna(eastern):
        return f"{day:%a} {day.day} {day:%b}"
    uk = eastern.tz_convert("Europe/London")
    return f"{uk:%a} {uk.day} {uk:%b %H:%M}"


def uk_kickoffs(games):
    """UK kickoff label for every row of a schedule frame; blank when the date columns are missing."""
    return pd.Series([uk_kickoff(game.get("gameday"), game.get("gametime")) for _, game in games.iterrows()],
                     index=games.index, dtype=object)


def weekly_table(games, starts, injuries=None, depth=None, rates=None, market=None):
    """One row per team in the selected games with the attempts-model estimate."""
    rows = []
    for _, game in games.iterrows():
        earlier = starts.season.lt(game.season) | (starts.season.eq(game.season) & starts.week.lt(game.week))
        history = starts.loc[earlier].sort_values(["season", "week"])
        spread = pd.to_numeric(game.get("spread_line"), errors="coerce")
        total = pd.to_numeric(game.get("total_line"), errors="coerce")
        for side, other, sign in (("away", "home", -1), ("home", "away", 1)):
            player_id, name, injury, start_chance, evidence = starter_candidate(game, side, history, injuries, depth, rates)
            row = {
                "Kickoff": uk_kickoff(game.get("gameday"), game.get("gametime")),
                "Game": f"{game.away_team} @ {game.home_team}", "Team": game[f"{side}_team"],
                "Opponent": game[f"{other}_team"], "QB": name, "Injury report": injury, "Chance of starting": start_chance,
                "Starter evidence": evidence, "player_id": player_id, "opponent_team": game[f"{other}_team"],
                "team_margin": sign * spread if pd.notna(spread) else None,
                "total_line": total if pd.notna(total) else None,
                "QB starts": int(history.player_id.eq(player_id).sum()) if player_id is not None else 0,
                "Status": game.get("Status", ""), "game_id": game.get("game_id"),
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
                    **{f"why: {key}": estimate[key] for key in WHY_COLUMNS},
                })
            rows.append(row)
    table = pd.DataFrame(rows)
    if "P(1+ INT)" in table:
        table["Fair odds (decimal)"] = fair_decimal_odds(table["P(1+ INT)"])
    if market is not None and not market.empty and not table.empty:
        table = table.merge(market, on=["game_id", "player_id"], how="left")
        table["Market fair odds"] = fair_decimal_odds(table["Market P(1+ INT)"])
        blank = pd.Series(float("nan"), index=table.index)
        checks = [value_check(p, o, u) for p, o, u in zip(table.get("P(1+ INT)", blank),
                                                          table.get("Best over price", blank), table.get("Best under price", blank))]
        table["Value check"] = [c[0] for c in checks]
        table["Model expected return"] = [c[1] for c in checks]
    return table.rename(columns={"team_margin": "Expected margin", "total_line": "Game total"})


MARKET_NUMBER_FORMATS = {
    "Model expected return": "percent", "Market fair odds": "decimal", "Best over price": "decimal",
    "Best under price": "decimal", "Market P(1+ INT)": "percent", "Books": "count",
}
NO_ODDS_YET = "Odds due Thursday"
MISSING = "–"


def _shown_number(value, kind):
    """Text for one market number, written the way Streamlit's number formats show it."""
    if pd.isna(value):
        return MISSING
    if kind == "percent":
        return f"{value * 100:,.1f}%"
    if kind == "count":
        return f"{int(value)}"
    return f"{value:.2f}"


def value_first(table):
    """Value rows first, then by the model's expected return (best first)."""
    if "Value check" not in table:
        return table
    rank = table["Value check"].fillna("").str.startswith("Value").map({True: 0, False: 1})
    return table.assign(_rank=rank, _edge=table["Model expected return"].fillna(-9)).sort_values(
        ["_rank", "_edge"], ascending=[True, False]).drop(columns=["_rank", "_edge"])


def market_display(table):
    """Display-only copy of the table: no market cell says "None".

    Rows with no saved odds read "Odds due Thursday" in Value check. Empty market numbers show a dash.
    Streamlit cannot leave a number cell blank, so these columns become text formatted as before.
    Run this after sorting, because the numbers become text.
    """
    if "Value check" not in table:
        return table
    shown = table.copy()
    priced = [c for c in ["Market P(1+ INT)", "Best over price", "Best under price"] if c in shown]
    has_odds = shown[priced].notna().any(axis=1) if priced else pd.Series(False, index=shown.index)
    check = shown["Value check"].astype(object)
    shown["Value check"] = check.where(has_odds, NO_ODDS_YET).where(check.notna() | ~has_odds, MISSING)
    for column, kind in MARKET_NUMBER_FORMATS.items():
        if column in shown:
            shown[column] = [_shown_number(v, kind) for v in shown[column]]
    return shown


COMPACT_COLUMNS = ["Value check", "QB", "Model odds", "Best price"]


def best_price(check, over, under):
    """The price for the side the value check flags: under when it says under, otherwise over."""
    return under if isinstance(check, str) and check.startswith("Value: under") else over


def compact_table(table):
    """Phone-friendly copy of the This week table: Value check, QB, Model odds and Best price.

    Display only: Model odds is the "Fair odds (decimal)" column renamed, and Best price is copied from
    Best over price or Best under price. Row order is kept, so run this after the value-first sort.
    """
    missing = pd.Series(MISSING, index=table.index, dtype=object)
    check = table["Value check"] if "Value check" in table else missing
    over = table["Best over price"] if "Best over price" in table else missing
    under = table["Best under price"] if "Best under price" in table else missing
    return pd.DataFrame({
        "Value check": check,
        "QB": table["QB"] if "QB" in table else missing,
        "Model odds": table["Fair odds (decimal)"] if "Fair odds (decimal)" in table else float("nan"),
        "Best price": [best_price(c, o, u) for c, o, u in zip(check, over, under)],
    }, index=table.index)[COMPACT_COLUMNS]


def odds_captured_line(odds):
    """One line saying when the saved odds were last quoted, from the newest quoted_at_utc."""
    if odds is None or odds.empty or "quoted_at_utc" not in odds:
        return "No odds captured yet"
    newest = pd.to_datetime(odds.quoted_at_utc, utc=True, errors="coerce").max()
    if pd.isna(newest):
        return "No odds captured yet"
    return f"Odds last captured: {newest:%Y-%m-%d %H:%M} UTC"


LOW_CREDITS = 100


def credits_status(credits):
    """("warning" or "info", message) for the newest saved Odds API credit check."""
    if credits is None or credits.empty or not {"checked_at_utc", "credits_remaining"} <= set(credits.columns):
        return "info", "Credits not checked yet"
    checks = pd.DataFrame({"checked": pd.to_datetime(credits.checked_at_utc, utc=True, errors="coerce"),
                           "left": pd.to_numeric(credits.credits_remaining, errors="coerce")}).dropna()
    if checks.empty:
        return "info", "Credits not checked yet"
    newest = checks.sort_values("checked", kind="stable").iloc[-1]
    left = int(newest.left)
    message = f"Odds API credits left this month: {left} of {FREE_CREDITS} (checked {newest.checked:%Y-%m-%d %H:%M} UTC)"
    if left < LOW_CREDITS:
        return "warning", (message + ". The free credits are running low, so odds captures may stop before "
                           "the month resets.")
    return "info", message


def render_credits(credits):
    level, message = credits_status(credits)
    (st.warning if level == "warning" else st.caption)(message)


def render_weekly(schedule, fetched, starts, now, predictions=None, injuries=None, depth=None, rates=None, odds=None):
    st.subheader("This week's quarterbacks")
    st.caption(odds_captured_line(odds))
    if schedule is None:
        st.info("Schedule unavailable.")
        return
    st.caption(f"Schedule retrieved {fetched:%Y-%m-%d %H:%M} UTC. Kickoff times are UK time.")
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
        st.dataframe(selected.assign(Kickoff=uk_kickoffs(selected))[["Kickoff", "away_team", "home_team", "Status"]],
                     hide_index=True)
        st.info("Quarterback history is unavailable, so no estimates can be shown.")
        return
    market = None
    if odds is not None and not odds.empty:
        market = market_view(odds, kickoff_times(schedule))
    table = weekly_table(selected, starts, injuries, depth, rates, market)
    table = market_display(value_first(table))
    shown = [c for c in ["Value check", "Model expected return", "QB", "Team", "Game", "Kickoff", "P(1+ INT)",
                         "Fair odds (decimal)", "Market fair odds", "Best over price", "Best under price",
                         "Market P(1+ INT)", "Injury report", "Chance of starting", "Books",
                         "Expected attempts", "Expected margin", "Game total", "QB INT per 100 attempts",
                         "Defence factor", "QB starts", "Starter evidence", "Status", "Actual starter", "Actual INTs"] if c in table]
    if "Injury report" in table:
        table = table.assign(**{"Injury report": table["Injury report"].map(injury_report_label)})
    if st.toggle("Compact view", value=True, help="Show only Value check, QB, Model odds and Best price. Turn off to see every column."):
        st.dataframe(compact_table(table), hide_index=True, width="stretch", column_config={
            "Value check": st.column_config.TextColumn(help=f"Value when the model expects at least {VALUE_THRESHOLD:.0%} return per £1 at the best available price on that side. \"{NO_ODDS_YET}\" means no odds are saved for this QB yet."),
            "Model odds": st.column_config.NumberColumn(format="%.2f", help="The model's fair price for over 0.5: 1 ÷ P(1+ INT). Called Fair odds (decimal) in the full table."),
            "Best price": market_text_column(help="Best saved US sportsbook price for the side the value check flags: the under price for an under flag, otherwise the over price. Margin included."),
        })
    else:
        render_full_table(table, shown)
    render_why(table)
    render_weekly_notes(predictions)


def render_full_table(table, shown):
    """The full This week table with every column, unchanged by the compact view."""
    percent_cols = ["P(1+ INT)", "Chance of starting"]
    st.dataframe(as_percent(table[shown], percent_cols), hide_index=True, width="stretch", column_config={
        "P(1+ INT)": PERCENT,
        "Chance of starting": percent_column(help=START_CHANCE_HELP),
        "Market P(1+ INT)": market_text_column(help="Median across US sportsbooks of the over-0.5 price with the bookmaker margin removed, from the latest saved quote before kickoff."),
        "Fair odds (decimal)": st.column_config.NumberColumn(format="%.2f", help="The model's fair price for over 0.5: 1 ÷ P(1+ INT)."),
        "Market fair odds": market_text_column(help="The bookmakers' price with their margin removed: 1 ÷ Market P(1+ INT)."),
        "Best over price": market_text_column(help="Highest decimal price for over 0.5 interceptions among saved US sportsbook quotes, margin included."),
        "Best under price": market_text_column(help="Highest decimal price for under 0.5 interceptions among saved US sportsbook quotes, margin included."),
        "Value check": st.column_config.TextColumn(help=f"Value when the model expects at least {VALUE_THRESHOLD:.0%} return per £1 at the best available price on that side. \"{NO_ODDS_YET}\" means no odds are saved for this QB yet."),
        "Books": market_text_column(),
        "Model expected return": market_text_column(help="If the model were exactly right: model probability × best price − 1, for the better side."),
        "Expected attempts": st.column_config.NumberColumn(format="%.1f"),
        "Expected margin": st.column_config.NumberColumn(format="%+.1f", help="Points the team is expected to win by (negative = underdog), from the schedule's betting line."),
        "QB INT per 100 attempts": st.column_config.NumberColumn(format="%.2f", help="QB's rate, heavily pulled toward the league rate."),
        "Defence factor": st.column_config.NumberColumn(format="%.2f", help="Above 1 means this defence intercepts more often than average."),
    })


def render_weekly_notes(predictions):
    """Notes and the track record shown under the This week table in both views."""
    st.caption(
        "Chance of starting: how often a team's previous starter with the same injury designation started, 2018 onward. "
        "Injury reports come out Wednesday to Friday, so early in the week the column assumes no designation. "
        "Market columns appear once odds have been captured for this week (US sportsbooks only)."
    )
    st.caption(
        "P(1+ INT) assumes the named QB starts. Fair odds = 1 ÷ probability, with no bookmaker margin. "
        f"Value check: a side is marked value when the model expects at least {VALUE_THRESHOLD:.0%} return per £1 at the best "
        "saved US price, margin included. Prices are from the last capture and may have moved; UK books may differ."
    )
    st.warning(
        "The model's edge is not proven. It beat a coin flip in 2025 but not so far in 2026, and it has not yet been "
        "tested against bookmaker prices. Treat value flags as hypotheses to track, not bets to place.", icon="⚠️",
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


def render_leg_scorecard(ledger, kickoffs, settled, market, odds):
    """Does the model add anything to the market? Blend weight and closing line value, leg by leg."""
    st.subheader("Leg scorecard: does the model add anything to the bookmakers?")
    st.caption(
        "Accas multiply whatever edge each leg has, so these checks come first. Both use frozen forecasts and saved "
        "prices only. Until a few hundred QB-games are in, expect wide ranges that include zero."
    )
    blend = blend_weight(settled, market)
    if blend:
        cols = st.columns(3)
        cols[0].metric("Best weight on the model", f"{blend['Best model weight']:.0%}",
                       help="Forecast = weight × model + (1 − weight) × market (no margin). 0% means trust the market only.")
        cols[1].metric("95% range", f"{blend['95% low']:.0%} to {blend['95% high']:.0%}")
        cols[2].metric("Settled priced QB-games", blend["QB-games"])
        st.caption(
            f"Log loss: market only {blend['Log loss market only']:.4f}, model only {blend['Log loss model only']:.4f}, "
            f"best blend {blend['Log loss at best weight']:.4f} (lower is better; {blend['Weeks']} weeks). If the range "
            "reaches 0%, there is no evidence yet that the model improves on the market."
        )
    else:
        st.info("Blend weight appears once QB-games with saved prices have results.")
    moves = price_movement(first_forecasts(ledger, kickoffs), odds, kickoffs) if odds is not None else pd.DataFrame()
    summary = movement_summary(moves)
    if not summary:
        st.info(
            "Closing line value appears once a game has both a price saved when the forecast was frozen and a closing "
            "price saved in the hour before kickoff (captured automatically from this week)."
        )
        return
    cols = st.columns(3)
    cols[0].metric("Average move towards model", f"{summary['Average move towards model']:+.1%}",
                   help="How far the market's no-margin probability moved, between the forecast and kickoff, in the direction the model disagreed.")
    cols[1].metric("Moved towards / away", f"{summary['Share moved towards model']:.0%} / {summary['Share moved away']:.0%}")
    clv = summary["Average closing line value"]
    cols[2].metric("Closing line value of flags", "n/a" if pd.isna(clv) else f"{clv:+.1%}",
                   help="Opening best price × closing no-margin probability − 1, for value flags. Positive means the flag beat the closing price.")
    flag_text = "" if pd.isna(clv) else (
        f" Flags ({summary['Flags']}): closing line value {summary['CLV 95% low']:+.1%} to {summary['CLV 95% high']:+.1%}.")
    st.caption(
        f"{summary['QB-games']} QB-games. 95% range for the move: {summary['Move 95% low']:+.1%} to "
        f"{summary['Move 95% high']:+.1%} (resampling whole weeks).{flag_text} Prices that keep moving towards the model "
        "are the earliest sign of a real edge, well before profit and loss means anything."
    )
    with st.expander("Every QB-game"):
        move_cols = ["Model P", "Opening market P", "Closing market P", "Move towards model", "Closing line value"]
        st.dataframe(as_percent(moves.drop(columns=["season", "game_id", "player_id"]), move_cols), hide_index=True,
                     column_config={c: PERCENT for c in move_cols})


def render_prospective_record(schedule, odds, appearances):
    """Frozen forecasts scored after the games, and the paper record of value flags."""
    st.subheader("Prospective record: frozen forecasts")
    ledger = st.cache_data(ttl=900, show_spinner=False)(load_ledger)(remote=True)
    if ledger.empty or schedule is None:
        st.info("No frozen forecasts yet. They are saved automatically before kickoff each Thursday, Sunday and Monday.")
        return
    kickoffs = kickoff_times(schedule)
    forecasts = latest_forecasts(ledger, kickoffs)
    settled = settle(forecasts, appearances if appearances is not None else pd.DataFrame(
        columns=["season", "week", "team", "player_id", "interceptions"]))
    counts = settled.Result.value_counts()
    st.caption(
        f"{len(settled)} QB-games forecast before kickoff since {ledger.frozen_at_utc.min()[:10]}: "
        f"{int(counts.get('1+ INT', 0) + counts.get('No INT', 0))} settled, {int(counts.get('Pending', 0))} pending, "
        f"{int(counts.get('Void (did not play)', 0))} void. These were never seen by the model's tuning, so this is the cleanest test."
    )
    market = market_view(odds, kickoffs) if odds is not None and not odds.empty else None
    scores = forecast_scores(settled, market)
    if scores.empty:
        st.info("No frozen forecast has a result yet. Scores appear after the first games finish and nflverse updates (usually the next day).")
    else:
        st.dataframe(scores, hide_index=True, column_config={
            "Log loss": st.column_config.NumberColumn(format="%.4f"), "Brier": st.column_config.NumberColumn(format="%.4f")})
        st.caption("Lower is better. Fewer than a few hundred QB-games is mostly noise.")
    render_leg_scorecard(ledger, kickoffs, settled, market, odds)
    st.subheader("Paper record of value flags (£1 per flag, no real bets)")
    bets = paper_bets(settled, market)
    if bets.empty:
        st.info("No value flags with saved prices yet.")
        return
    summary = paper_summary(bets)
    if summary:
        cols = st.columns(4)
        cols[0].metric("Settled flags", summary["Bets settled"])
        cols[1].metric("Profit", f"£{summary['Profit (£)']:+.2f}")
        cols[2].metric("Return on stake", f"{summary['Return on stake']:+.1%}")
        cols[3].metric("Largest drawdown", f"£{summary['Largest drawdown (£)']:.2f}")
        st.caption(
            f"95% interval for return on stake: {summary['95% interval low']:+.1%} to {summary['95% interval high']:+.1%} "
            "(resampling whole weeks). A positive figure over a few weeks is not evidence of a lasting edge. "
            f"{summary['Pending']} pending, {summary['Voids']} void."
        )
    st.dataframe(as_percent(bets.drop(columns=["season", "week"]), ["Model expected return"]), hide_index=True, column_config={
        "Price": st.column_config.NumberColumn(format="%.2f"),
        "Model expected return": PERCENT,
        "Profit": st.column_config.NumberColumn(format="£%+.2f"),
    })


def render_model_research(starts, schedule, predictions=None, odds=None, start_outcomes=None, appearances=None):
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
    st.dataframe(as_percent(table, ["Forecast", "Observed"]), hide_index=True,
                 column_config={"Forecast": PERCENT, "Observed": PERCENT})
    st.line_chart(table.set_index("Forecast band")[["Forecast", "Observed"]] * 100)
    st.caption("Well calibrated forecasts have Observed close to Forecast in every band. Small bands are noisy.")
    by_season = pd.DataFrame({c: scored.assign(_l=log_loss(scored.one_plus, scored[c])).groupby("season")._l.mean()
                              for c in forecasts + ["Constant 50%"] if c != "Constant 50%"})
    by_season["Constant 50%"] = 0.69315
    by_season.insert(0, "Starts", scored.groupby("season").size())
    st.subheader("Log loss by season")
    st.dataframe(by_season.reset_index(), hide_index=True)

    render_prospective_record(schedule, odds, appearances)

    if start_outcomes is not None and not start_outcomes.empty:
        st.subheader("Chance of starting from injury reports")
        st.caption("Incumbent = the team's starter in its previous game. Rates use every completed season; the check below scores each season using only earlier seasons.")
        st.dataframe(as_percent(start_rates(start_outcomes), ["Chance of starting"]), hide_index=True,
                     column_config={"Chance of starting": PERCENT})
        checks = [validate_start_rates(start_outcomes, season).assign(Season=season)
                  for season in sorted(start_outcomes.season.unique())[2:]]
        checks = [c for c in checks if not c.empty]
        if checks:
            st.dataframe(pd.concat(checks).pivot(index="Season", columns="Forecast", values="Brier").reset_index(),
                         hide_index=True, column_config={"By injury category": st.column_config.NumberColumn(format="%.4f"),
                                                         "One overall rate": st.column_config.NumberColumn(format="%.4f")})
            st.caption("Brier score for predicting whether the incumbent starts; lower is better.")

    st.subheader("Model versus saved bookmaker odds")
    render_credits(st.cache_data(ttl=900, show_spinner=False)(load_credits)(remote=True))
    saved = pd.DataFrame() if odds is None else odds.loc[pd.to_numeric(odds.point, errors="coerce").eq(0.5)].dropna(subset=["game_id", "player_id"])
    if saved.empty or schedule is None:
        st.info("No saved interception odds yet. Once the weekly odds capture runs, finished games are scored here automatically.")
    else:
        try:
            compared = market_comparison(saved, scored.rename(columns={"Attempts model": "Model"}), schedule)
        except (ValueError, KeyError) as error:
            compared = pd.DataFrame()
            st.warning(f"Could not compare saved odds: {error}")
        if compared.empty:
            st.info(f"{saved.game_id.nunique()} games have saved odds, but none has finished yet.")
        else:
            per_start = compared.groupby(["game_id", "player_id"]).agg(
                one_plus=("one_plus", "first"), Market=("Market", "median"), Model=("Model", "first"), League=("League", "first"))
            st.dataframe(pd.DataFrame({
                "Forecast": ["Market (no-vig median)", "Attempts model", "League rate", "Constant 50%"],
                "Finished starts": len(per_start),
                "Log loss": [log_loss(per_start.one_plus, per_start[c]).mean() for c in ["Market", "Model", "League"]]
                            + [log_loss(per_start.one_plus, [0.5] * len(per_start)).mean()],
            }), hide_index=True, column_config={"Log loss": st.column_config.NumberColumn(format="%.5f")})
            st.caption("Scored on the same finished starts. With fewer than a few hundred starts, differences are mostly noise. Prices are from US sportsbooks.")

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
