import streamlit as st
import pandas as pd
from datetime import datetime, timezone

import importlib
import sys

# This project's own files, in the order they depend on each other.
LOCAL_MODULES = ("datastore", "data", "model", "matchup", "starters", "odds", "paper", "research", "weekly")


def refresh_local_modules():
    """Reload this project's files that the server already has in memory.

    After a merge, Streamlit Cloud reruns app.py with the new code but can keep
    an older copy of a file such as weekly.py loaded. Then a newly added
    function looks missing and the app stops with an ImportError.
    """
    for name in LOCAL_MODULES:
        if name in sys.modules:
            importlib.reload(sys.modules[name])


def import_local_names():
    from data import fixture_status, load_depth_chart, load_injuries, load_player_stats, read_schedule, reconcile_appearances, starter_coverage
    from model import HISTORY_START, add_game_context
    from odds import load_odds
    from starters import incumbent_outcomes, normalise_teams, start_rates
    from weekly import render_model_research, render_weekly, uk_kickoffs, validated_predictions
    from research import baseline_calibration, chronological_baseline, paired_baseline_scores
    return locals()


try:
    globals().update(import_local_names())
except ImportError:
    refresh_local_modules()
    globals().update(import_local_names())

st.set_page_config(page_title="NFL Interception Lab", layout="wide")
st.title("NFL Interception Lab")
st.caption("Descriptive research • Historical NFL statistics • No betting recommendations")
EXPLAINER_URL = "https://claude.ai/artifact/FvcSjSeN8Fq4EnZysckV8N"
st.markdown(f"New here? [How this works]({EXPLAINER_URL}), a plain-English guide to the model and the table.")
load = st.cache_data(ttl=3600, show_spinner=False)(load_player_stats)
@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule():
    schedule = read_schedule()
    return schedule, datetime.now(timezone.utc)

def render_fixture_schedule(schedule, fetched_at, season):
    st.caption("Schedule data via nflverse. Kickoff times are UK time.")
    if schedule is None:
        st.info("Schedule unavailable.")
        return None, None
    st.caption(f"Schedule fetched {fetched_at:%Y-%m-%d %H:%M} UTC.")
    current = schedule.loc[schedule.season.eq(season) & schedule.game_type.eq("REG")].copy()
    weeks = sorted(current.week.dropna().unique())
    if not weeks:
        st.info("Current season schedule unavailable.")
        return None, None
    current["Status"] = fixture_status(current, datetime.now(timezone.utc))
    upcoming = current.loc[current.Status.eq("Upcoming"), "week"].dropna()
    default = upcoming.min() if not upcoming.empty else weeks[-1]
    week = st.selectbox("Fixture week", weeks, index=weeks.index(default))
    games = current.loc[current.week.eq(week)]
    shown = games.assign(Kickoff=uk_kickoffs(games))
    fields = ["Kickoff", "away_team", "home_team", "away_score", "home_score", "Status"]
    st.dataframe(shown[[field for field in fields if field in shown]], hide_index=True)
    return week, games


year = datetime.now(timezone.utc).year
seasons = st.sidebar.multiselect("Seasons", list(range(HISTORY_START,year+1)), default=list(range(max(2023, year - 2), year + 1)))
if st.sidebar.button("Refresh source data"):
    load.clear()
    load_schedule.clear()
try:
    schedule, schedule_fetched = load_schedule()
except Exception as e:
    schedule, schedule_fetched = None, None
    st.warning(f"Schedule metadata unavailable: {e}")
frames = []
times = []
for season in seasons:
    try:
        d,t = load(season)
        d["season"] = season
        frames.append(d)
        times.append(t)
    except Exception as e:
        st.warning(f"{season}: source unavailable: {e}")
audit = reconcile_appearances(pd.concat(frames, ignore_index=True), schedule) if frames else pd.DataFrame()
d = audit.copy()
if times:
    st.caption(f"Oldest selected player data fetch: {min(times):%Y-%m-%d %H:%M} UTC. Refreshes on access after one hour. Source includes QB appearances with at least one pass attempt.")
cohort = st.sidebar.radio("QB appearances", ["All appearances","Schedule-matched starters only","Schedule-matched + inferred starters"])
if not audit.empty and cohort == "Schedule-matched starters only":
    d = d[d["Starter status"]=="Starter"].copy()
if not audit.empty and cohort == "Schedule-matched + inferred starters":
    d = d[d["Reconciled status"].isin(["Starter","Inferred starter"])].copy()
st.caption(f"Active sample: {cohort} — {len(d)} appearances. Unknown starter status is excluded from starter-only samples.")


def model_appearances():
    """All QB appearances from 2018 onward for the model, independent of the sidebar selection."""
    pieces = []
    for season in range(HISTORY_START, year + 1):
        try:
            pieces.append(load(season)[0].assign(season=season))
        except Exception:
            if season < year:
                return pd.DataFrame()
    if not pieces or schedule is None:
        return pd.DataFrame()
    return reconcile_appearances(pd.concat(pieces, ignore_index=True), schedule)


with st.spinner("Loading quarterback history since 2018…"):
    all_appearances = model_appearances()
    starts = (add_game_context(all_appearances.loc[all_appearances["Starter status"].eq("Starter")], schedule)
              if not all_appearances.empty else pd.DataFrame())
predictions = validated_predictions(starts) if not starts.empty else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def injury_reports(last_season):
    pieces = []
    for season in range(HISTORY_START, last_season + 1):
        try:
            pieces.append(load_injuries(season))
        except Exception:
            continue
    return normalise_teams(pd.concat(pieces, ignore_index=True)) if pieces else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def depth_chart(season):
    try:
        return load_depth_chart(season)
    except Exception:
        return pd.DataFrame()


injuries = injury_reports(year)
start_outcomes = incumbent_outcomes(starts, injuries) if not starts.empty and not injuries.empty else pd.DataFrame()
rates = None
if not start_outcomes.empty:
    earlier = start_outcomes.loc[start_outcomes.season.lt(year)]
    rates = start_rates(earlier if not earlier.empty else start_outcomes).set_index("Injury category")["Chance of starting"].to_dict()
odds = st.cache_data(ttl=900, show_spinner=False)(load_odds)(remote=True)
weekly, overview, qb, defence, fixtures, research = st.tabs(
    ["This week", "Overview", "QB explorer", "Defence explorer", "Fixture archive", "Research"]
)
with weekly:
    render_weekly(schedule, schedule_fetched, starts, datetime.now(timezone.utc), predictions, injuries, depth_chart(year), rates, odds)
if d.empty:
    with fixtures:
        render_fixture_schedule(schedule, schedule_fetched, year)
        st.info("Historical quarterback context is unavailable for the current selection.")
    for tab in (overview, qb, defence, research):
        with tab:
            st.info("No qualifying quarterback observations. Check the season and cohort filters.")
    st.stop()
def summary(data, group):
    out = data.groupby(group, dropna=False, observed=True).agg(games=("one_plus","size"), attempts=("attempts","sum"), interceptions=("interceptions","sum"), games_with_int=("one_plus","sum")).reset_index()
    out["Attempts per appearance"] = (out.attempts/out.games).round(1)
    out["INT per attempt %"] = (100*out.interceptions/out.attempts).round(2)
    out["Games with INT %"] = (100*out.games_with_int/out.games).round(1)
    # Wilson interval for observed appearance frequency.
    n = out.games.where(out.games>0)
    p = out.games_with_int/n
    z = 1.96
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*((p*(1-p)/n+z*z/(4*n*n))**0.5)/(1+z*z/n)
    out["95% CI lower"] = (100*(center-half)).round(1)
    out["95% CI upper"] = (100*(center+half)).round(1)
    return out.rename(columns={"games":"Appearances","attempts":"Pass attempts","interceptions":"Interceptions","games_with_int":"Appearances with INT","Games with INT %":"Appearances with INT %","player_display_name":"Quarterback","opponent_team":"Opponent","season":"Season"})
with overview:
    a,b,c = st.columns(3)
    a.metric("QB appearances",len(d))
    b.metric("Interceptions",int(d.interceptions.sum()))
    c.metric("Appearances with INT",f"{d.one_plus.mean():.1%}")
    st.dataframe(summary(d,"season"),hide_index=True)
    st.subheader("All quarterback statistics")
    minimum = st.slider("Minimum appearances",1,30,5)
    ranks = summary(d,"player_display_name")
    st.dataframe(ranks[ranks["Appearances"]>=minimum],hide_index=True)
with qb:
    player = st.selectbox("Quarterback",sorted(d.player_display_name.dropna().unique()))
    p = d[d.player_display_name==player].sort_values(["season","week"])
    st.subheader("Current-season performance")
    current_qb = p[p.season==year]
    current_league = d[d.season==year]
    if not current_qb.empty:
        a,b,c1,c2 = st.columns(4)
        a.metric("Appearances",len(current_qb))
        b.metric("Interceptions",int(current_qb.interceptions.sum()))
        c1.metric("Pass attempts per appearance",f"{current_qb.attempts.mean():.1f}")
        c2.metric("Appearances with INT",f"{current_qb.one_plus.mean():.1%}")
        st.caption("Current-season comparison uses the same active QB cohort for the player and league.")
        comparison = pd.DataFrame({"Metric":["Appearances with INT (%)","INT per attempt (%)","Attempts per appearance"],"Quarterback":[100*current_qb.one_plus.mean(),100*current_qb.interceptions.sum()/current_qb.attempts.sum(),current_qb.attempts.mean()],"League":[100*current_league.one_plus.mean(),100*current_league.interceptions.sum()/current_league.attempts.sum(),current_league.attempts.mean()]})
        st.dataframe(comparison.round(2),hide_index=True)
        st.subheader("Current-season game log")
        fields=[x for x in ["week","opponent_team","Venue","attempts","interceptions","Starter status"] if x in current_qb.columns]
        st.dataframe(current_qb.sort_values("week",ascending=False)[fields].rename(columns={"week":"Week","opponent_team":"Opponent","attempts":"Pass attempts","interceptions":"Interceptions"}),hide_index=True)
        st.bar_chart(current_qb.groupby("week").interceptions.sum().rename("Interceptions"))
    else:
        st.info("No current-season appearances in the active sample. Check the season and cohort filters.")
    with st.expander("Historical season comparison"):
        st.dataframe(summary(p,"season"),hide_index=True)
    st.caption(f"Selected-season league benchmark: {100*d.interceptions.sum()/d.attempts.sum():.2f}% interceptions per attempt across {len(d)} QB appearances.")
    st.subheader("Home vs away (schedule designation)")
    st.dataframe(summary(p,"Venue"),hide_index=True)
    st.subheader("Recent appearances")
    st.caption("Historical windows are descriptive; confidence intervals are approximate and do not account for dependence between games.")
    st.caption("Windows include only seasons selected in the sidebar; sample sizes may be smaller than the requested window.")
    windows = []
    for n in [4,8,16]:
        sample = p.tail(n)
        windows.append({"Window":f"Last {n}", "Appearances":len(sample), "Attempts per appearance":round(sample.attempts.mean(),1), "INT per attempt %":round(100*sample.interceptions.sum()/sample.attempts.sum(),2), "Appearances with INT %":round(100*sample.one_plus.mean(),1)})
    st.dataframe(pd.DataFrame(windows),hide_index=True)
    p["Game"] = p.season.astype(str)+" W"+p.week.astype(str)
    st.bar_chart(p.set_index("Game")["interceptions"])
    st.subheader("Rolling interception frequency")
    rolling = pd.DataFrame({f"Last {n} appearances":100*p.one_plus.rolling(n,min_periods=n).mean().values for n in [4,8,16]},index=p.Game)
    st.line_chart(rolling)
    st.dataframe(p[[c for c in ["season","week","recent_team","team","opponent_team","attempts","interceptions"] if c in p]],hide_index=True)
with defence:
    if "opponent_team" in d:
        st.dataframe(summary(d,"opponent_team"),hide_index=True)
        st.subheader("Historical sacks of opposing quarterbacks")
        sack_col = next((x for x in ["sacks_suffered","passing_sacks","sacks"] if x in d.columns),None)
        if sack_col:
            sample = d.dropna(subset=[sack_col])
            sacks = sample.groupby("opponent_team").agg(Appearances=("attempts","size"),Pass_attempts=("attempts","sum"),Sacks=(sack_col,"sum")).reset_index()
            sacks["Sacks per 100 attempts plus sacks"] = (100*sacks.Sacks/(sacks.Pass_attempts+sacks.Sacks)).round(2)
            st.caption("QB sacks suffered, grouped by opponent; not total pressures or a complete defensive dropback measure. Respects active QB sample.")
            st.dataframe(sacks,hide_index=True)
        else:
            st.info("QB sacks field unavailable.")
    else:
        st.info("Opponent field unavailable in this source.")
with fixtures:
    week, games = render_fixture_schedule(schedule, schedule_fetched, year)
    st.subheader("Historical league context")
    period = st.selectbox("Historical period", ["Current season","Previous season","Selected seasons"], key="fixture_period")
    if week is not None:
        hist = d[(d.season<year)|((d.season==year)&(d.week<week))].copy()
        if period=="Current season":
            hist=hist[hist.season==year]
        elif period=="Previous season":
            hist=hist[hist.season==year-1]
        st.caption("Only selected seasons and weeks preceding the selected fixture week are included. These are retrospective league aggregates, not forecasts.")
        if not hist.empty:
            st.dataframe(summary(hist,"season"),hide_index=True)
        else:
            st.info("No observations for this period. Select additional seasons in the sidebar.")
    if games is not None:
        st.subheader("Fixture team performance")
        options = games.reset_index(drop=True)
        choice = st.selectbox("Select fixture", list(options.index), format_func=lambda i: f"{options.loc[i,'away_team']} @ {options.loc[i,'home_team']}")
        game = options.loc[choice]
        if game.Status != "Completed":
            st.info("Starting quarterbacks are unconfirmed for this fixture.")
        else:
            away_qb = game.get("away_qb_name")
            home_qb = game.get("home_qb_name")
            if pd.notna(away_qb) and pd.notna(home_qb):
                st.caption(f"Schedule-listed QBs for the completed game — {game.away_team} {away_qb}, {game.home_team} {home_qb}.")
        st.caption("Historical team aggregates only; not projected lineups or game predictions. Active season, period and QB cohort filters apply.")
        team_col = next((x for x in ["team","recent_team"] if x in hist.columns),None)
        if team_col and "opponent_team" in hist.columns:
            cols = st.columns(2)
            for col, team in zip(cols,[game.away_team,game.home_team]):
                with col:
                    st.subheader(team)
                    offense = hist[hist[team_col]==team].copy()
                    defense = hist[hist.opponent_team==team].copy()
                    st.markdown("**Quarterback season statistics**")
                    if not offense.empty:
                        st.dataframe(summary(offense,"player_display_name"),hide_index=True)
                        with st.expander("Quarterback weekly game logs"):
                            fields=[x for x in ["season","week","player_display_name","opponent_team","Venue","attempts","interceptions","Starter status"] if x in offense.columns]
                            st.dataframe(offense.sort_values(["season","week"],ascending=False)[fields],hide_index=True)
                    st.markdown("**Passing performance — selected period**")
                    if not offense.empty:
                        a,b=st.columns(2)
                        a.metric("Interceptions thrown",int(offense.interceptions.sum()))
                        b.metric("QB appearances with INT",f"{offense.one_plus.mean():.1%}")
                        weekly=offense.groupby(["season","week"]).interceptions.sum().reset_index()
                        weekly["Week"]=weekly.season.astype(str)+" W"+weekly.week.astype(int).astype(str).str.zfill(2)
                        st.bar_chart(weekly.set_index("Week")["interceptions"])
                        st.caption("Weekly interceptions thrown in the active QB sample.")
                        recent=offense.sort_values(["season","week"])
                        recent=recent[recent[["season","week"]].apply(tuple,axis=1).isin(recent[["season","week"]].drop_duplicates().tail(4).apply(tuple,axis=1))]
                        st.caption(f"Last four observed team weeks: {int(recent.interceptions.sum())} interceptions across {len(recent)} QB appearances.")

                    if not offense.empty:
                        st.dataframe(summary(offense,"Venue"),hide_index=True)
                        st.caption(f"Passing sample: {len(offense)} QB appearances.")
                    else:
                        st.info("No passing observations in selected period.")
                    st.markdown("**Defensive performance — selected period**")
                    if not defense.empty:
                        a,b=st.columns(2)
                        a.metric("Opposing QB interceptions",int(defense.interceptions.sum()))
                        b.metric("Opposing QB appearances with INT",f"{defense.one_plus.mean():.1%}")
                        weekly=defense.groupby(["season","week"]).interceptions.sum().reset_index()
                        weekly["Week"]=weekly.season.astype(str)+" W"+weekly.week.astype(int).astype(str).str.zfill(2)
                        st.bar_chart(weekly.set_index("Week")["interceptions"])
                        st.caption("Weekly interceptions thrown by opposing QBs in the active sample.")

                    if not defense.empty:
                        st.dataframe(summary(defense,"Venue"),hide_index=True)
                        sack_col = next((x for x in ["sacks_suffered","passing_sacks","sacks"] if x in defense.columns),None)
                        if sack_col:
                            valid = defense.dropna(subset=[sack_col])
                            denom = valid.attempts.sum()+valid[sack_col].sum()
                            if denom>0:
                                st.metric("Historical sacks per 100 attempts plus sacks",f"{100*valid[sack_col].sum()/denom:.2f}")
                                st.caption(f"Sack sample: {len(valid)} opposing QB appearances.")
                        st.caption("Venue in defensive table refers to the opposing quarterback's venue.")
                    else:
                        st.info("No defensive observations in selected period.")
        else:
            st.info("Team identifiers unavailable.")
        st.subheader("Historical completed game context")
        past = schedule[(schedule.game_type=="REG") & (schedule.season.isin(seasons)) & ((schedule.season<year)|((schedule.season==year)&(schedule.week<week)))].dropna(subset=["home_score","away_score"]).copy()
        if period=="Current season":
            past=past[past.season==year]
        elif period=="Previous season":
            past=past[past.season==year-1]
        rows=[]
        for team in [game.away_team,game.home_team]:
            for venue in ["Home","Away"]:
                side=venue.lower()
                other="away" if side=="home" else "home"
                sample=past[past[side+"_team"]==team]
                if not sample.empty:
                    margin=sample[side+"_score"]-sample[other+"_score"]
                    rows.append({"Team":team,"Venue":venue,"Completed games":len(sample),"Average points scored":round(sample[side+"_score"].mean(),1),"Average points allowed":round(sample[other+"_score"].mean(),1),"Average scoring margin":round(margin.mean(),1)})
        if rows:
            st.dataframe(pd.DataFrame(rows),hide_index=True)
        else:
            st.info("No completed games in selected period.")
with research:
    render_model_research(starts, schedule, predictions, odds, start_outcomes, all_appearances)
    st.subheader("Data quality")
    st.caption("Starter status uses schedule QB identifiers where available. Unknown records are not inferred. Coverage is limited to appearances with at least one pass attempt.")
    st.dataframe(audit.groupby(["season","Starter status"],dropna=False).size().rename("Appearances").reset_index(),hide_index=True)
    st.dataframe(audit.groupby(["season","Venue"],dropna=False).size().rename("Appearances").reset_index(),hide_index=True)
    st.caption("Retrospective associations only. Actual pass attempts are not pre-game forecasts.")
    st.subheader("Passing volume and interceptions")
    st.caption("Percentage of QB appearances with at least one interception, grouped by actual pass attempts. Not a pre-game prediction.")
    d["Attempt band"] = pd.cut(d.attempts,[0,10,20,30,40,50,float("inf")],labels=["1–10","11–20","21–30","31–40","41–50","51+"])
    bands = summary(d,"Attempt band")
    bands = bands[bands["Appearances"]>0]
    st.bar_chart(bands.set_index("Attempt band")["Appearances with INT %"],sort=False)
    st.dataframe(bands,hide_index=True)
    st.subheader("League home vs away")
    st.caption("Home and away refer to schedule designation, including designated home teams at neutral venues.")
    venue = summary(d,"Venue")
    st.bar_chart(venue.set_index("Venue")["Appearances with INT %"])
    st.dataframe(venue,hide_index=True)
    st.markdown("Source: [nflverse](https://github.com/nflverse/nflverse-data/releases). Historical odds are not included. Starter metadata coverage is reported above.")

    st.subheader("Historical baseline validation")
    st.caption("The league benchmark uses schedule-matched starters from earlier selected season-weeks. The retrospective cohort is defined using completed-game schedule IDs.")
    base = audit[audit["Starter status"]=="Starter"].copy()
    weeks = chronological_baseline(base)
    if not weeks.empty:
        n=weeks["count"].sum()
        st.metric("Historical baseline Brier score",f"{weeks['Squared error total'].sum()/n:.4f}")
        st.metric("Held-out QB appearances",int(n))
        st.metric("Constant 50% benchmark Brier score", "0.2500")
        st.caption("Brier score: mean squared probability error; lower is better. A constant 50% benchmark scores 0.25. The first 100 or more observations are reserved for initial history.")
        weeks["Week"]=weeks.season.astype(str)+" W"+weeks.week.astype(int).astype(str).str.zfill(2)
        st.line_chart(weeks.set_index("Week")[["Baseline","Observed frequency"]]*100)
        st.subheader("League baseline calibration")
        calibration = baseline_calibration(weeks)
        st.dataframe(
            calibration,
            column_config={
                "Mean forecast": st.column_config.NumberColumn(format="percent"),
                "Observed frequency": st.column_config.NumberColumn(format="percent"),
            },
            hide_index=True,
        )
        st.caption("Rates are weighted by held-out appearances. Populated bands describe historical calibration. Repeated quarterbacks and shared games introduce dependence.")
    else:
        st.info("Select more seasons to provide sufficient earlier starter observations.")

    st.subheader("Baseline comparison on shared outcomes")
    paired = paired_baseline_scores(audit)
    if paired.empty:
        st.info("Select more historical seasons to compare the training cohorts.")
    else:
        st.caption("All baselines score the same schedule-matched QB appearances. Each uses only earlier selected weeks and needs at least 100 training appearances. A negative difference favours the baseline over the constant 50% forecast.")
        st.dataframe(
            paired, hide_index=True,
            column_config={
                "Brier": st.column_config.NumberColumn(format="%.6f"),
                "Difference vs 50%": st.column_config.NumberColumn(format="%+.6f"),
            },
        )

    st.subheader("Historical consistency across seasons")
    st.caption("Descriptive comparison of schedule-matched starter appearances. Differences are not necessarily causal or predictive.")
    if not base.empty:
        season_venue = summary(base,["season","Venue"])
        st.dataframe(season_venue,hide_index=True)
        st.line_chart(season_venue.pivot(index="Season",columns="Venue",values="Appearances with INT %"))
        st.subheader("Season-to-season league variation")
        st.dataframe(summary(base,"season"),hide_index=True)

    st.subheader("Reconciled starter classifications")
    st.caption("Inferred starter means the only qualifying QB row for a team-week with a mismatching schedule ID; this is not independent confirmation. Multiple candidates remain unresolved. Historical baseline validation retains the schedule-matched cohort.")
    st.dataframe(audit.groupby(["season","Reconciled status"]).size().rename("Appearances").reset_index(),hide_index=True)
    st.subheader("Starter classification sensitivity")
    sensitivity = audit[audit["Reconciled status"].isin(["Starter","Inferred starter"])].copy()
    if not sensitivity.empty:
        st.dataframe(summary(sensitivity,"Reconciled status"),hide_index=True)
        st.caption("Compare observed outcomes in schedule-matched and inferred samples; differences may reflect selection bias.")
    st.subheader("Historical starter coverage audit")
    if schedule is None:
        st.info("Coverage audit requires schedule metadata.")
    else:
        coverage, issues = starter_coverage(audit, schedule, seasons)
        st.dataframe(coverage, hide_index=True)
        st.caption("Each completed team-game contributes one coverage record. A missing match may reflect zero attempts, feed timing or identifier errors.")
        with st.expander("Individual game reconciliation", expanded=True):
            if issues.empty:
                st.success("No discrepancies found in completed game identifier matches.")
            else:
                st.dataframe(issues, hide_index=True)
                st.download_button("Download reconciliation CSV", issues.to_csv(index=False), "starter_reconciliation.csv", "text/csv")
