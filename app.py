import streamlit as st
import pandas as pd
from datetime import datetime, timezone

st.set_page_config(page_title="NFL Interception Lab", layout="wide")
st.title("NFL Interception Lab")
st.caption("Descriptive research • Historical NFL statistics • No betting recommendations")
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
@st.cache_data(ttl=3600, show_spinner=False)
def load(season):
    errors = []
    for path in [f"stats_player/stats_player_week_{season}.parquet", f"player_stats/player_stats_{season}.parquet"]:
        try:
            d = pd.read_parquet(BASE + path)
            aliases = {"player_display_name": ["player_name", "display_name"], "interceptions": ["passing_interceptions"], "attempts": ["passing_attempts", "pass_attempts"], "season_type": ["game_type"], "opponent_team": ["opponent"], "position": ["position_group"]}
            for target, candidates in aliases.items():
                if target not in d.columns:
                    for candidate in candidates:
                        if candidate in d.columns:
                            d = d.rename(columns={candidate: target})
                            break
            required = {"player_display_name","position","attempts","interceptions","week","season_type"}
            if not required.issubset(d.columns):
                raise ValueError(f"Missing columns: {sorted(required-set(d.columns))}. Available: {list(d.columns)}")
            return d, datetime.now(timezone.utc)
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError("; ".join(errors))

@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule():
    return pd.read_csv(BASE + "schedules/games.csv")

year = datetime.now(timezone.utc).year
seasons = st.sidebar.multiselect("Seasons", list(range(2023,year+1)), default=[year])
if st.sidebar.button("Refresh source data"):
    load.clear()
    load_schedule.clear()
if not seasons:
    st.stop()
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
if not frames:
    st.stop()
d = pd.concat(frames, ignore_index=True)
d = d[(d.position=="QB") & (d.season_type=="REG") & (d.attempts>0)].copy()
# Match historical schedule starter IDs, never infer starters from passing volume.
d["Starter status"] = "Unknown"
d["Venue"] = "Unknown"
try:
    s = load_schedule()
    team_col = next((x for x in ["team","recent_team"] if x in d.columns),None)
    if team_col and {"home_qb_id","away_qb_id","home_team","away_team","season","week"}.issubset(s.columns):
        home = s[["season","week","home_team","home_qb_id"]].rename(columns={"home_team":"join_team","home_qb_id":"starter_id"})
        home["venue_join"] = "Home"
        away = s[["season","week","away_team","away_qb_id"]].rename(columns={"away_team":"join_team","away_qb_id":"starter_id"})
        away["venue_join"] = "Away"
        lookup = pd.concat([home,away],ignore_index=True).drop_duplicates(["season","week","join_team"],keep=False)
        d = d.merge(lookup,left_on=["season","week",team_col],right_on=["season","week","join_team"],how="left",validate="many_to_one")
        d["Venue"] = d.venue_join.fillna("Unknown")
        if "player_id" in d:
            known = d.starter_id.notna() & d.player_id.notna()
            d.loc[known,"Starter status"] = "Non-starter"
            d.loc[known & (d.player_id==d.starter_id),"Starter status"] = "Starter"
except Exception as e:
    st.warning(f"Starter metadata unavailable: {e}")
d["one_plus"] = (d.interceptions>0).astype(int)
st.caption(f"Oldest selected source fetch: {min(times):%Y-%m-%d %H:%M} UTC. Refreshes on access after one hour. Source includes QB appearances with at least one pass attempt.")
# Inference is separate from schedule-ID verification.
d["Reconciled status"] = d["Starter status"]
team_key = next((x for x in ["team","recent_team"] if x in d.columns),None)
if team_key and "starter_id" in d.columns:
    groups = d.groupby(["season","week",team_key],dropna=False)
    counts = groups["one_plus"].transform("size")
    matches = groups["Starter status"].transform(lambda x: (x=="Starter").sum())
    mismatch = (matches==0) & d.starter_id.notna()
    d.loc[mismatch & (counts==1),"Reconciled status"]="Inferred starter"
    d.loc[mismatch & (counts>1),"Reconciled status"]="Unresolved"
audit = d.copy()
cohort = st.sidebar.radio("QB appearances", ["All appearances","Verified starters only","Verified + inferred starters"])
if cohort == "Verified starters only":
    d = d[d["Starter status"]=="Starter"].copy()
if cohort == "Verified + inferred starters":
    d = d[d["Reconciled status"].isin(["Starter","Inferred starter"])].copy()
st.caption(f"Active sample: {cohort} — {len(d)} appearances. Unknown starter status is excluded from starter-only samples.")
if d.empty:
    st.warning("No qualifying observations.")
    st.stop()
def summary(data, group):
    out = data.groupby(group, dropna=False).agg(games=("one_plus","size"), attempts=("attempts","sum"), interceptions=("interceptions","sum"), games_with_int=("one_plus","sum")).reset_index()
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
overview,qb,defence,fixtures,research = st.tabs(["Overview","QB explorer","Defence explorer","Weekly fixtures","Research"])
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
    st.caption("Official schedule data via nflverse. Fixture listing only; no projected starters or betting signals.")
    try:
        schedule = load_schedule()
        current = schedule[(schedule.season==year)&(schedule.game_type=="REG")].copy()
        if current.empty:
            st.info("Current season schedule unavailable.")
        else:
            weeks = sorted(current.week.dropna().unique())
            upcoming = current[current.home_score.isna()]
            default = upcoming.week.min() if not upcoming.empty else weeks[-1]
            week = st.selectbox("Fixture week",weeks,index=weeks.index(default))
            games = current[current.week==week]
            st.dataframe(games[[col for col in ["gameday","gametime","away_team","home_team","away_score","home_score"] if col in games]],hide_index=True)
    except Exception as e:
        st.warning(f"Schedule unavailable: {e}")
    st.subheader("Historical league context")
    period = st.selectbox("Historical period", ["Current season","Previous season","Selected seasons"], key="fixture_period")
    if "week" in locals():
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
    if "games" in locals() and not games.empty and "hist" in locals():
        st.subheader("Fixture team performance")
        options = games.reset_index(drop=True)
        choice = st.selectbox("Select fixture", list(options.index), format_func=lambda i: f"{options.loc[i,'away_team']} @ {options.loc[i,'home_team']}")
        game = options.loc[choice]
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
    st.caption("Retrospective league-level benchmark only. Each season-week is evaluated using earlier selected weeks; no individual fixture forecasts or market comparisons.")
    base = audit[audit["Starter status"]=="Starter"].copy()
    weeks = base.groupby(["season","week"]).one_plus.agg(["sum","count"]).reset_index().sort_values(["season","week"])
    weeks["Prior observations"] = weeks["count"].cumsum().shift(1)
    weeks["Prior events"] = weeks["sum"].cumsum().shift(1)
    weeks = weeks[weeks["Prior observations"]>=100].copy()
    if not weeks.empty:
        weeks["Baseline"] = weeks["Prior events"]/weeks["Prior observations"]
        weeks["Observed frequency"] = weeks["sum"]/weeks["count"]
        weeks["Squared error total"] = weeks["sum"]*(1-weeks["Baseline"])**2+(weeks["count"]-weeks["sum"])*weeks["Baseline"]**2
        n=weeks["count"].sum()
        st.metric("Historical baseline Brier score",f"{weeks['Squared error total'].sum()/n:.4f}")
        st.metric("Held-out QB appearances",int(n))
        st.caption("Brier score: mean squared probability error; lower is better. A constant 50% benchmark scores 0.25. The first 100 or more observations are reserved for initial history.")
        weeks["Week"]=weeks.season.astype(str)+" W"+weeks.week.astype(int).astype(str).str.zfill(2)
        st.line_chart(weeks.set_index("Week")[["Baseline","Observed frequency"]]*100)
    else:
        st.info("Select more seasons to provide sufficient earlier starter observations.")

    st.subheader("Historical consistency across seasons")
    st.caption("Descriptive comparison of verified starter appearances. Differences are not necessarily causal or predictive.")
    if not base.empty:
        season_venue = summary(base,["season","Venue"])
        st.dataframe(season_venue,hide_index=True)
        st.line_chart(season_venue.pivot(index="Season",columns="Venue",values="Appearances with INT %"))
        st.subheader("Season-to-season league variation")
        st.dataframe(summary(base,"season"),hide_index=True)

    st.subheader("Reconciled starter classifications")
    st.caption("Inferred starter means the only qualifying QB row for a team-week with a mismatching schedule ID; this is not independent confirmation. Multiple candidates remain unresolved. Historical baseline validation retains the original verified-only cohort.")
    st.dataframe(audit.groupby(["season","Reconciled status"]).size().rename("Appearances").reset_index(),hide_index=True)
    st.subheader("Starter classification sensitivity")
    sensitivity = audit[audit["Reconciled status"].isin(["Starter","Inferred starter"])].copy()
    if not sensitivity.empty:
        st.dataframe(summary(sensitivity,"Reconciled status"),hide_index=True)
        st.caption("Compare observed outcomes in schedule-matched and inferred samples; differences may reflect selection bias.")
    st.subheader("Historical starter coverage audit")
    try:
        sched = load_schedule()
        completed = sched[(sched.game_type=="REG") & sched.season.isin(seasons)].dropna(subset=["home_score","away_score"])
        expected = completed.groupby("season").size()*2
        observed = audit.groupby("season").size()
        verified = base.groupby("season").size()
        unknown = audit[audit["Starter status"]=="Unknown"].groupby("season").size()
        coverage = pd.DataFrame({"Completed team games":expected,"QB appearances":observed,"Verified starter appearances":verified,"Unknown QB appearances":unknown}).fillna(0)
        coverage["Team games minus verified appearances"] = coverage["Completed team games"]-coverage["Verified starter appearances"]
        st.dataframe(coverage.reset_index(),hide_index=True)
        st.caption("Differences are diagnostic, not proof of missing games: zero-attempt starters, identifier mismatches, feed timing and duplicate records may affect counts.")
        st.dataframe(audit.groupby(["season","Starter status"]).size().rename("Appearances").reset_index(),hide_index=True)
    except Exception as e:
        st.info(f"Coverage audit unavailable: {e}")

    with st.expander("Individual game reconciliation", expanded=True):
        try:
            records=[]
            team_col=next((x for x in ["team","recent_team"] if x in audit.columns),None)
            if not team_col or "player_id" not in audit.columns:
                st.info("Required identifiers unavailable.")
            else:
                for _,g in completed.iterrows():
                    for side in ["home","away"]:
                        team=g[side+"_team"]
                        expected_id=g.get(side+"_qb_id")
                        sample=audit[(audit.season==g.season)&(audit.week==g.week)&(audit[team_col]==team)]
                        matched=sample[sample.player_id==expected_id]
                        if len(matched)!=1:
                            records.append({"Season":g.season,"Week":g.week,"Team":team,"Schedule QB":g.get(side+"_qb_name"),"Schedule QB ID":expected_id,"Observed QBs":"; ".join(sample.player_display_name.astype(str)),"Observed IDs":"; ".join(sample.player_id.astype(str)),"Matching records":len(matched),"Diagnostic":"No qualifying QB rows" if sample.empty else "Missing schedule ID" if pd.isna(expected_id) else "No matching qualifying QB ID" if matched.empty else "Duplicate matching records"})
                if records:
                    issues=pd.DataFrame(records)
                    st.dataframe(issues,hide_index=True)
                    st.download_button("Download reconciliation CSV",issues.to_csv(index=False),"starter_reconciliation.csv","text/csv")
                else:
                    st.success("No discrepancies found in completed game identifier matches.")
                st.caption("This audit does not infer starters or change classifications. A missing match may reflect zero attempts, source omissions or identifier errors.")
        except Exception as e:
            st.warning(f"Reconciliation unavailable: {e}")
