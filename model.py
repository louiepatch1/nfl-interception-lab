"""Attempts-based interception model, chronological replay and honest scoring.

The model treats interceptions as rare events per pass attempt:

    expected interceptions = QB rate per attempt x defence factor x expected attempts x game-script factor
    P(1+ interception)     = 1 - exp(-expected interceptions)

Every quantity is estimated only from starts in earlier weeks. See EVALUATION_PROTOCOL.md.
"""

import numpy as np
import pandas as pd

HISTORY_START = 2018
TUNING = (2020, 2024)
VALIDATION = 2025
TEST_START = (2026, 14)

# Chosen on the 2020-2024 tuning period by mean log loss (see tune_model.py and DEVELOPMENT.md).
CONFIG = {"kq": 3200, "kd": 2400, "ka": 8, "decay": 0.3, "g": 0.01, "recent": 16}
MIN_HISTORY = 500


def period_of(season, week):
    """Name the protocol period that a target season-week belongs to."""
    if (season, week) >= TEST_START:
        return "Test"
    if season == VALIDATION:
        return "Validation"
    if TUNING[0] <= season <= TUNING[1]:
        return "Tuning"
    if season > VALIDATION:
        return "Inspected 2026"
    return "Warm-up"


def team_game_context(schedule):
    """One row per team-game with the expected margin from that team's side and the game total."""
    games = schedule.loc[schedule.game_type.isin(["REG", "POST"])]
    spread = pd.to_numeric(games.get("spread_line"), errors="coerce") if "spread_line" in games else np.nan
    total = pd.to_numeric(games.get("total_line"), errors="coerce") if "total_line" in games else np.nan
    sides = []
    for side, sign in (("home", 1), ("away", -1)):
        sides.append(pd.DataFrame({
            "season": games.season, "week": games.week, "team": games[f"{side}_team"],
            "team_margin": sign * spread, "total_line": total,
        }))
    context = pd.concat(sides, ignore_index=True)
    return context.drop_duplicates(["season", "week", "team"], keep=False)


def add_game_context(starts, schedule):
    if schedule is None:
        return starts.assign(team_margin=np.nan, total_line=np.nan)
    starts = starts.drop(columns=["team_margin", "total_line"], errors="ignore")
    return starts.merge(team_game_context(schedule), on=["season", "week", "team"], how="left")


def _attempt_context_fit(history):
    """Least squares: attempts ~ 1 + team margin + game total, on earlier starts with lines."""
    rows = history.dropna(subset=["team_margin", "total_line"])
    mean_attempts = history.attempts.mean()
    if len(rows) < 50:
        return np.array([mean_attempts, 0.0, 0.0]), 44.0
    total_mean = rows.total_line.mean()
    design = np.column_stack([np.ones(len(rows)), rows.team_margin, rows.total_line - total_mean])
    coef, *_ = np.linalg.lstsq(design, rows.attempts.to_numpy(float), rcond=None)
    return coef, total_mean


def _context_attempts(frame, coef, total_mean):
    margin = frame.team_margin.fillna(0).to_numpy(float)
    total = frame.total_line.fillna(total_mean).to_numpy(float)
    return coef[0] + coef[1] * margin + coef[2] * (total - total_mean)


def predict(history, targets, season, config=CONFIG):
    """Probability of 1+ interception for each target row, from earlier history only."""
    weight = np.exp(-config["decay"] * (season - history.season.to_numpy(float)))
    h = history.assign(_w=weight, _wi=weight * history.interceptions, _wa=weight * history.attempts)
    league_rate = h._wi.sum() / h._wa.sum()
    qb = h.groupby("player_id")[["_wi", "_wa"]].sum()
    defence = h.groupby("opponent_team")[["_wi", "_wa"]].sum()
    qi = targets.player_id.map(qb._wi).fillna(0).to_numpy(float)
    qa = targets.player_id.map(qb._wa).fillna(0).to_numpy(float)
    di = targets.opponent_team.map(defence._wi).fillna(0).to_numpy(float)
    da = targets.opponent_team.map(defence._wa).fillna(0).to_numpy(float)
    qb_rate = (qi + config["kq"] * league_rate) / (qa + config["kq"])
    defence_factor = (di + config["kd"] * league_rate) / (da + config["kd"]) / league_rate

    coef, total_mean = _attempt_context_fit(history)
    residual = history.attempts.to_numpy(float) - _context_attempts(history, coef, total_mean)
    recent = (history.assign(_res=residual).sort_values(["season", "week"])
              .groupby("player_id").tail(config["recent"]).groupby("player_id")._res.agg(["sum", "count"]))
    qb_volume = (targets.player_id.map(recent["sum"]).fillna(0)
                 / (targets.player_id.map(recent["count"]).fillna(0) + config["ka"])).to_numpy(float)
    expected_attempts = np.clip(_context_attempts(targets, coef, total_mean) + qb_volume, 10, 60)
    script = np.exp(-config["g"] * targets.team_margin.fillna(0).to_numpy(float))
    expected_ints = qb_rate * defence_factor * expected_attempts * script
    # Extra columns for the "Why this number?" breakdown. They are read-outs only; nothing below feeds the probability.
    counts = history.groupby("player_id")[["interceptions", "attempts"]].sum()
    raw_rate = np.divide(qi, qa, out=np.full_like(qa, np.nan), where=qa > 0)
    return pd.DataFrame({
        "QB INT per attempt": qb_rate, "Defence factor": defence_factor,
        "Expected attempts": expected_attempts, "Expected INTs": expected_ints,
        "Probability": 1 - np.exp(-expected_ints),
        "QB INTs in history": targets.player_id.map(counts.interceptions).fillna(0).to_numpy(float),
        "QB attempts in history": targets.player_id.map(counts.attempts).fillna(0).to_numpy(float),
        "QB weighted INTs": qi, "QB weighted attempts": qa,
        "QB raw INT per attempt": raw_rate, "League INT per attempt": np.full(len(targets), league_rate),
        "Shrinkage attempts": np.full(len(targets), float(config["kq"])),
        "Game-script factor": script,
    }, index=targets.index)


def replay(starts, config=CONFIG, first_season=TUNING[0], min_history=MIN_HISTORY):
    """Predict every schedule-matched start week by week, using strictly earlier weeks only."""
    if starts.empty or "opponent_team" not in starts:
        return pd.DataFrame()
    pieces = []
    order = starts.season * 100 + starts.week
    for key, targets in starts.groupby(order, sort=True):
        season, week = divmod(int(key), 100)
        if season < first_season:
            continue
        history = starts.loc[order < key]
        if len(history) < min_history:
            continue
        league = history.one_plus.mean()
        pieces.append(targets.assign(
            Probability=predict(history, targets, season, config).Probability,
            League=league, Period=period_of(season, week),
        ))
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def log_loss(outcome, probability):
    p = np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6)
    y = np.asarray(outcome, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(outcome, probability):
    return (np.asarray(outcome, float) - np.asarray(probability, float)) ** 2


def scorecard(predictions, forecasts, reference="Constant 50%", draws=2000, seed=0):
    """Per period: mean log loss and Brier, with week-clustered bootstrap intervals for the gap to a reference."""
    rows = []
    rng = np.random.default_rng(seed)
    frame = predictions.assign(**{"Constant 50%": 0.5})
    groups = [("All scored", frame), *[(p, frame.loc[frame.Period.eq(p)]) for p in ["Tuning", "Validation", "Inspected 2026", "Test"]]]
    for period, sample in groups:
        if sample.empty:
            continue
        weeks = sample.season * 100 + sample.week
        losses = {name: pd.DataFrame({"week": weeks, "ll": log_loss(sample.one_plus, sample[name]),
                                      "br": brier(sample.one_plus, sample[name])}).groupby("week").sum()
                  for name in forecasts + [reference]}
        counts = sample.groupby(weeks).size().to_numpy()
        boot = rng.integers(0, len(counts), (draws, len(counts)))
        for name in forecasts + [reference]:
            row = {"Period": period, "Forecast": name, "Starts": len(sample),
                   "Log loss": losses[name].ll.sum() / len(sample), "Brier": losses[name].br.sum() / len(sample)}
            if name != reference:
                gap = (losses[name].ll - losses[reference].ll).to_numpy()
                samples = gap[boot].sum(axis=1) / counts[boot].sum(axis=1)
                row["Log loss vs 50%"] = gap.sum() / len(sample)
                row["95% interval low"], row["95% interval high"] = np.percentile(samples, [2.5, 97.5])
            rows.append(row)
    return pd.DataFrame(rows)


def calibration(outcome, probability, edges=(0, 0.35, 0.42, 0.48, 0.54, 0.6, 1)):
    frame = pd.DataFrame({"y": np.asarray(outcome, float), "p": np.asarray(probability, float)})
    frame["band"] = pd.cut(frame.p, list(edges), include_lowest=True)
    table = frame.groupby("band", observed=True).agg(Starts=("y", "size"), Forecast=("p", "mean"), Observed=("y", "mean"))
    table.index = [f"{interval.left:.0%}–{interval.right:.0%}" for interval in table.index]
    return table.rename_axis("Forecast band").reset_index()


def fair_decimal_odds(probability):
    """Decimal odds with no bookmaker margin: 1 / probability."""
    probability = pd.to_numeric(pd.Series(probability), errors="coerce")
    return (1 / probability.where(probability.gt(0))).to_numpy()
