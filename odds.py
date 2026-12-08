"""Quarterback interception prop odds: capture from The Odds API and summarise against the model.

Snapshots are appended to data/odds/interception_odds.csv by .github/workflows/odds-capture.yml,
which saves the file to the `data` branch.
Only US sportsbooks carry player props on The Odds API. Prices are decimal.
"""

import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from datastore import read_saved_csv

ODDS_FILE = Path(__file__).resolve().parent / "data" / "odds" / "interception_odds.csv"
CREDITS_FILE = ODDS_FILE.parent / "api_credits.csv"  # one line per capture run: time and credits left
CREDITS_COLUMNS = ["checked_at_utc", "credits_remaining"]
FREE_CREDITS = 500  # The Odds API free plan, per month
API = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
MARKET = "player_pass_interceptions"
CLOSING_WINDOW = timedelta(minutes=60)  # the closing snapshot is taken within this time before kickoff
COLUMNS = ["quoted_at_utc", "captured_at_utc", "event_id", "commence_time", "game_id", "team", "player_id",
           "player_name", "sportsbook", "point", "over_decimal", "under_decimal"]

TEAM_CODES = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


def name_key(name):
    """Lower-case name without accents, punctuation or suffixes, for matching across sources."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z ]", "", text)
    return " ".join(w for w in text.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _eastern_date(commence):
    return pd.Timestamp(commence).tz_convert("America/New_York").strftime("%Y-%m-%d")


def match_game(schedule, home, away, commence):
    """nflverse game_id for an Odds API event, by teams and US Eastern kickoff date."""
    games = schedule.loc[schedule.home_team.eq(home) & schedule.away_team.eq(away)
                         & schedule.gameday.astype(str).eq(_eastern_date(commence))]
    return games.game_id.iloc[0] if len(games) == 1 else None


def repair_game_ids(odds, schedule):
    """Fill missing game_id from the quote's team and US Eastern kickoff date."""
    odds = odds.copy()
    missing = odds.game_id.isna() & odds.team.notna()
    for index in odds.index[missing]:
        date, team = _eastern_date(odds.at[index, "commence_time"]), odds.at[index, "team"]
        games = schedule.loc[schedule.gameday.astype(str).eq(date) & (schedule.home_team.eq(team) | schedule.away_team.eq(team))]
        if len(games) == 1:
            odds.at[index, "game_id"] = games.game_id.iloc[0]
    return odds


def parse_event(event, schedule, roster, captured_at):
    """Rows of paired over/under quotes for one event. roster: player_id, player_name, team."""
    home, away = TEAM_CODES.get(event.get("home_team")), TEAM_CODES.get(event.get("away_team"))
    commence = pd.Timestamp(event["commence_time"])
    game_id = match_game(schedule, home, away, commence) if home and away else None
    lookup = {}
    for row in roster.loc[roster.team.isin([home, away])].itertuples():
        lookup.setdefault(name_key(row.player_name), (row.player_id, row.team))
    rows = []
    for book in event.get("bookmakers", []):
        for market in book.get("markets", []):
            if market.get("key") != MARKET:
                continue
            prices = {}
            for outcome in market.get("outcomes", []):
                key = (outcome.get("description"), outcome.get("point"))
                prices.setdefault(key, {})[outcome.get("name")] = outcome.get("price")
            for (player, point), sides in prices.items():
                if "Over" not in sides or "Under" not in sides:
                    continue
                player_id, team = lookup.get(name_key(player), (None, None))
                rows.append({
                    "quoted_at_utc": market.get("last_update") or book.get("last_update") or captured_at,
                    "captured_at_utc": captured_at, "event_id": event.get("id"), "commence_time": event["commence_time"],
                    "game_id": game_id, "team": team, "player_id": player_id, "player_name": player,
                    "sportsbook": book.get("key"), "point": point,
                    "over_decimal": sides["Over"], "under_decimal": sides["Under"],
                })
    return rows


def capture(api_key, schedule, roster, now=None, days_ahead=4, get=None, within=None, skip_events=()):
    """Fetch current interception props for games starting within days_ahead. Returns (rows, credits left).

    within (a timedelta) overrides days_ahead, e.g. the closing snapshot only fetches games starting within
    the next hour. skip_events: event ids not to fetch again. Listing events is free; each game fetched
    costs one credit.
    """
    get = get or _get
    now = now or datetime.now(timezone.utc)
    horizon = within if within is not None else timedelta(days=days_ahead)
    captured_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    events = get(f"{API}/events", params={"apiKey": api_key}, timeout=30)
    rows, remaining = [], events.headers.get("x-requests-remaining")
    try:
        events.raise_for_status()
        for event in events.json():
            start = pd.Timestamp(event["commence_time"])
            if not (now < start <= now + horizon) or event["id"] in set(skip_events):
                continue
            response = get(f"{API}/events/{event['id']}/odds", timeout=30, params={
                "apiKey": api_key, "regions": "us", "markets": MARKET, "oddsFormat": "decimal", "dateFormat": "iso",
            })
            remaining = response.headers.get("x-requests-remaining", remaining)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            rows += parse_event(response.json(), schedule, roster, captured_at)
    except Exception as error:
        error.credits_remaining = remaining  # so the caller can still record the last balance the API reported
        raise
    return pd.DataFrame(rows, columns=COLUMNS), remaining


class _Response:
    def __init__(self, status_code, body, headers):
        self.status_code, self._body, self.headers = status_code, body, headers

    def json(self):
        import json
        return json.loads(self._body)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"The Odds API returned HTTP {self.status_code}: {self._body[:200]}")


def _get(url, params, timeout):
    import urllib.error
    import urllib.parse
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=timeout) as reply:
            return _Response(reply.status, reply.read().decode(), dict(reply.headers))
    except urllib.error.HTTPError as error:
        return _Response(error.code, error.read().decode(), dict(error.headers))


def closing_captured(odds, window=CLOSING_WINDOW):
    """Event ids that already have a snapshot taken within window before their kickoff."""
    if odds.empty:
        return set()
    captured = pd.to_datetime(odds.captured_at_utc, utc=True, errors="coerce")
    start = pd.to_datetime(odds.commence_time, utc=True, errors="coerce")
    near = captured.lt(start) & captured.ge(start - window)
    return set(odds.loc[near, "event_id"].dropna())


def load_odds(path=ODDS_FILE, remote=False):
    """Saved odds snapshots. remote=True reads the newest copy from the data branch (see datastore.py)."""
    dtype = {"game_id": str, "player_id": str, "sportsbook": str, "event_id": str}
    if remote:
        frame = read_saved_csv("data/odds/interception_odds.csv", path, dtype=dtype)
        return pd.DataFrame(columns=COLUMNS) if frame is None else frame
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype=dtype)


def save_credits(remaining, now, path=CREDITS_FILE):
    """Append the time (UTC) and the credits left this month, from the x-requests-remaining header."""
    credits = pd.to_numeric(pd.Series([remaining]), errors="coerce").iloc[0]
    line = pd.DataFrame([{"checked_at_utc": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "credits_remaining": None if pd.isna(credits) else int(credits)}], columns=CREDITS_COLUMNS)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)


def load_credits(path=CREDITS_FILE, remote=False):
    """Saved credit checks, or None if there are none. remote=True reads the data-branch copy (see datastore.py)."""
    if remote:
        return read_saved_csv("data/odds/api_credits.csv", path)
    return pd.read_csv(path) if Path(path).exists() else None


def market_view(odds, kickoffs):
    """Latest pre-kickoff 0.5-line quote per book; then per QB-game the median no-vig probability and best prices.

    kickoffs: game_id and kickoff (timezone-aware).
    """
    quotes = odds.loc[pd.to_numeric(odds.point, errors="coerce").eq(0.5)].dropna(subset=["game_id", "player_id"]).copy()
    if quotes.empty:
        return pd.DataFrame(columns=["game_id", "player_id", "Books", "Market P(1+ INT)", "Best over price", "Best under price", "Quote time"])
    quotes["quoted"] = pd.to_datetime(quotes.quoted_at_utc, utc=True, errors="coerce")
    quotes = quotes.merge(kickoffs, on="game_id")
    quotes = quotes.loc[quotes.quoted.lt(quotes.kickoff)]
    quotes = quotes.sort_values("quoted").drop_duplicates(["game_id", "player_id", "sportsbook"], keep="last")
    over, under = 1 / quotes.over_decimal, 1 / quotes.under_decimal
    quotes["novig"] = over / (over + under)
    return quotes.groupby(["game_id", "player_id"]).agg(**{
        "Books": ("sportsbook", "nunique"), "Market P(1+ INT)": ("novig", "median"),
        "Best over price": ("over_decimal", "max"), "Best under price": ("under_decimal", "max"),
        "Quote time": ("quoted", "max"),
    }).reset_index()


def kickoff_times(schedule):
    games = schedule[["game_id", "gameday", "gametime"]].dropna().drop_duplicates("game_id")
    kickoff = pd.to_datetime(games.gameday + " " + games.gametime, errors="coerce")
    return games.assign(kickoff=kickoff.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT"))[["game_id", "kickoff"]]
