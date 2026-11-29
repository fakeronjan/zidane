"""
generate_data.py - reads zidane_ratings_final.csv.gz and writes JSON files for the web frontend.
Run after zidane.py. Outputs to docs/data/.
"""

import pandas as pd
import numpy as np
import json
import os
import re
from bisect import bisect_right
from datetime import date, datetime, timezone

os.makedirs('docs/data/teams', exist_ok=True)

print("Reading ratings...")
df = pd.read_csv('zidane_ratings_final.csv.gz')
df['date'] = pd.to_datetime(df['date']).dt.date
df['last_match_date'] = pd.to_datetime(df['last_match_date'], errors='coerce').dt.date

# COVID 2019-20: Copa del Rey final was deferred 10 months to 2021-04-03 -
# the CL Final (Aug 23, 2020) was NOT the last game of that season. This is
# the lone exception to the "CL Final closes the European club season" rule.
SEASON_COMPLETE_OVERRIDES = {
    '2019-20': date(2021, 5, 1),
}


# Build CL-Final-date-per-season lookup directly from the games CSV. This
# anchors the season-complete gate to the actual game date, so the badge
# logic adapts automatically to schedule drift (Qatar WC 2022-23 pushed the
# final to June 10; 2024+ has settled back to late May).
def _season_from_date(d):
    return f"{d.year}-{str(d.year+1)[-2:]}" if d.month >= 8 else f"{d.year-1}-{str(d.year)[-2:]}"

_cl_games_for_dates = pd.read_csv(
    'all_club_games.csv', parse_dates=['date'], usecols=['date', 'competition', 'neutral'])
_cl_games_for_dates = _cl_games_for_dates[
    _cl_games_for_dates['competition'] == 'Champions League'
].dropna(subset=['date']).copy()
_cl_games_for_dates['season'] = _cl_games_for_dates['date'].apply(_season_from_date)
_cl_final_date_by_season = (
    _cl_games_for_dates.groupby('season')['date'].max().dt.date.to_dict()
)

# For the live current season, the "max CL game date" above is just the
# latest game scraped so far (e.g. League Phase matchday 1 in September) -
# NOT the actual Final, which won't happen until next May/June. Since today
# is always past whatever's been scraped, trusting that max date flips
# season_is_complete true the moment any current-season CL game lands.
# zidane.py sources the live season's CL games from football-data.org, which
# tags the real Final via `neutral` (only the FINAL-stage game sets it
# True) - so for that one season, require an actual neutral=True row before
# treating the max date as the Final. Historical seasons never set
# `neutral` (openfootball doesn't track it) but are always fully complete
# by the time they're in the data, so the plain max-date shortcut stays
# correct for them.
_current_live_season = _season_from_date(date.today())
if _current_live_season in _cl_final_date_by_season:
    _real_final_played = (
        (_cl_games_for_dates['season'] == _current_live_season) &
        (_cl_games_for_dates['neutral'] == True)
    ).any()
    if not _real_final_played:
        del _cl_final_date_by_season[_current_live_season]


def season_is_complete(season_str):
    """Season is complete once today is past that season's CL Final game date.
    CL Final is the last game of the European club calendar every year
    except 2019-20 (COVID-deferred Copa del Rey, handled via override).
    Returns False if no CL Final date is known - current in-progress seasons
    where the Final hasn't been played yet, or future seasons not in data."""
    if season_str in SEASON_COMPLETE_OVERRIDES:
        return date.today() > SEASON_COMPLETE_OVERRIDES[season_str]
    cl_final = _cl_final_date_by_season.get(season_str)
    if cl_final is None:
        return False
    return date.today() > cl_final

# Fix finish labels for any in-progress seasons still in the cached CSV.
# zidane.py now handles this correctly on a fresh run; this patch covers
# the window between the code change and the next cron execution.
# Backwards-compat: an older cached CSV may not have domestic_cup_finish.
if 'domestic_cup_finish' not in df.columns:
    df['domestic_cup_finish'] = ''

for season in df['season'].unique():
    if not season_is_complete(season):
        df.loc[(df['season'] == season) & (df['domestic_finish'] == 'Champion'), 'domestic_finish'] = '1st'
        df.loc[(df['season'] == season) & (df['domestic_finish'] == 'Runner-Up'), 'domestic_finish'] = '2nd'
        df.loc[df['season'] == season, 'cl_finish'] = ''
        df.loc[df['season'] == season, 'el_finish'] = ''
        df.loc[df['season'] == season, 'domestic_cup_finish'] = ''
        # Strip end-of-competition flags - zidane.py sets them to the latest
        # date seen, which for an in-progress season is just "today" rather
        # than the actual final.
        if 'is_cl_final_day' in df.columns:
            df.loc[df['season'] == season, 'is_cl_final_day'] = 0
        if 'is_domestic_final_day' in df.columns:
            df.loc[df['season'] == season, 'is_domestic_final_day'] = 0

def clean(val):
    if pd.isna(val):
        return ''
    return str(val)

def slug(name):
    return re.sub(r'[^\w]', '_', name).strip('_')

from zidane_seasons import league_season_labels
from zidane_rules import ordered_table


def date_to_season(d):
    if d.month >= 8:
        return f"{d.year}-{str(d.year+1)[-2:]}"
    return f"{d.year-1}-{str(d.year)[-2:]}"

# ── Season records ────────────────────────────────────────────────────────────
# Cumulative W-D-L per team per season, computed from raw game data.
# Shootout winner counts as a W (same logic as CL/EL knockouts).
print("Computing season records...")
DOMESTIC_LEAGUES = {'EPL', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1'}

games_raw = pd.read_csv('all_club_games.csv', parse_dates=['date'])
games_raw['home_score'] = pd.to_numeric(games_raw['home_score'], errors='coerce')
games_raw['away_score'] = pd.to_numeric(games_raw['away_score'], errors='coerce')
games_raw = games_raw.dropna(subset=['home_score', 'away_score']).copy()
games_raw['season'] = games_raw['date'].apply(date_to_season)
# League games take their season from the fixture calendar (zidane_seasons):
# July kickoffs and the COVID-delayed 2019-20 finishes otherwise land in the
# wrong season and inflate games played.
_lg = games_raw['competition'].isin(DOMESTIC_LEAGUES)
games_raw.loc[_lg, 'season'] = league_season_labels(games_raw.loc[_lg])

# Build season overrides for CL/EL games whose comp_season differs from the
# date-computed season (e.g. the 2020 COVID bubble: Aug 2020 CL games → 2019-20).
_euro = games_raw[
    games_raw['competition'].isin({'Champions League', 'Europa League'}) &
    games_raw['comp_season'].notna() &
    (games_raw['comp_season'].str.strip() != '')
].copy()
_season_override = {}  # (team, date_str) -> correct season
for _, _row in _euro.iterrows():
    _ds = str(_row['date'].date())
    _cs = _row['comp_season'].strip()
    _derived = date_to_season(_row['date'].date())
    # Only override when the date-derived season is AFTER comp_season -- i.e.
    # the COVID bubble case where 2019-20 CL games carried into Aug 2020. NOT
    # the inverse (e.g. July CL qualifying rounds for the NEXT season, which
    # would wrongly re-season a defending champion's EOS snapshot -- bit
    # Liverpool 2004-05).
    if _derived > _cs:
        for _t in [_row['home_team'], _row['away_team']]:
            _season_override[(_t, _ds)] = _cs

if _season_override:
    df['season'] = df.apply(
        lambda r: _season_override.get((r['team'], str(r['date'])), r['season']),
        axis=1
    )

# League games only for the record column
games_dom = games_raw[games_raw['competition'].isin(DOMESTIC_LEAGUES)].copy()

def result_for(row, side):
    gf = row['home_score'] if side == 'home' else row['away_score']
    ga = row['away_score'] if side == 'home' else row['home_score']
    if gf > ga:
        return 'W'
    if ga > gf:
        return 'L'
    return 'D'

home_g = games_dom[['date', 'season', 'home_team']].copy()
home_g['team']   = games_dom['home_team']
home_g['result'] = games_dom.apply(lambda r: result_for(r, 'home'), axis=1)

away_g = games_dom[['date', 'season', 'away_team']].copy()
away_g['team']   = games_dom['away_team']
away_g['result'] = games_dom.apply(lambda r: result_for(r, 'away'), axis=1)

all_g = pd.concat([
    home_g[['date', 'season', 'team', 'result']],
    away_g[['date', 'season', 'team', 'result']],
]).sort_values(['team', 'season', 'date']).reset_index(drop=True)

# COVID patch: Serie A finished Aug 1-2, 2020. No other domestic league played in August 2020,
# so any domestic game in Aug 2020 belongs to the 2019-20 season, not 2020-21.
all_g.loc[
    (all_g['date'].dt.year == 2020) & (all_g['date'].dt.month == 8),
    'season',
] = '2019-20'

all_g['is_w'] = (all_g['result'] == 'W').astype(int)
all_g['is_d'] = (all_g['result'] == 'D').astype(int)
all_g['is_l'] = (all_g['result'] == 'L').astype(int)

all_g['cum_w'] = all_g.groupby(['team', 'season'])['is_w'].cumsum()
all_g['cum_d'] = all_g.groupby(['team', 'season'])['is_d'].cumsum()
all_g['cum_l'] = all_g.groupby(['team', 'season'])['is_l'].cumsum()
all_g['record'] = (all_g['cum_w'].astype(int).astype(str) + '-' +
                   all_g['cum_d'].astype(int).astype(str) + '-' +
                   all_g['cum_l'].astype(int).astype(str))

# For current standings: latest record per team in the current season.
# Derived from the actual latest ranking snapshot's season (matches COBI's
# pattern) rather than today's calendar date - a date-based guess flips to
# the next season on Aug 1 even though European leagues don't kick off until
# mid-August, which wrongly zeroed out every team's W-D-L/points for ~2 weeks.
current_season_label = df.loc[df['ranking_id'] == df['ranking_id'].max(), 'season'].iloc[0]
cur_records = (
    all_g[all_g['season'] == current_season_label]
    .sort_values('date')
    .groupby('team')['record']
    .last()
    .to_dict()
)

# ── League title and relegation odds (league_odds.py) ─────────────────────
# Monte Carlo of the rest of each league season at every matchday; finished
# seasons come from league_odds_cache/. Each snapshot row gets its club's
# latest odds on or before that date, in the club's own league.
print("Computing league title and relegation odds...")
import bisect
import league_odds
_lo_games = pd.read_csv('all_club_games.csv', low_memory=False)
_lo = league_odds.compute_cached(
    _lo_games, pd.read_csv('zidane_ratings_final.csv.gz', usecols=['date', 'team', 'rating_o', 'rating_d']),
    league_odds.league_games(_lo_games)['league_season'].max())
_lo['date'] = pd.to_datetime(_lo['date']).dt.date
# Rank within the league on each date (1 = most likely); clubs at 0 unranked.
for _col, _rk in (('title', 'title_rank'), ('releg', 'releg_rank')):
    _lo[_rk] = (_lo[_col].where(_lo[_col] > 0)
                .groupby([_lo['date'], _lo['league']]).rank(ascending=False, method='min'))
_lo['qual_rank'] = (_lo['cl_qual'].where(_lo['cl_qual'] > 0)
                    .groupby([_lo['date'], _lo['league']]).rank(ascending=False, method='min'))
_league_odds_series = {
    k: (g['date'].tolist(), list(zip(g['title'], g['title_rank'], g['releg'], g['releg_rank'],
                                     g['cl_qual'], g['qual_rank'])))
    for k, g in _lo.sort_values('date').groupby(['league', 'team'])
}
_ODDS_FIELDS = ('title_odds', 'title_odds_rank', 'releg_odds', 'releg_odds_rank',
                'cl_qual_odds', 'cl_qual_rank', 'cl_win_odds', 'cl_win_rank')

# ── Champions League winner odds (cl_odds.py), 2003-04 on ─────────────────
print("Computing Champions League odds...")
import cl_odds
_sched = pd.read_csv('cl_schedule.csv') if os.path.exists('cl_schedule.csv') else None
_co = cl_odds.compute_cached(_lo_games, pd.read_csv('zidane_ratings_final.csv.gz',
                                                    usecols=['date', 'team', 'rating_o', 'rating_d']), _sched)
_co['date'] = pd.to_datetime(_co['date']).dt.date
_co['rank'] = (_co['cl_win'].where(_co['cl_win'] > 0)
               .groupby(_co['date']).rank(ascending=False, method='min'))
_cl_last_date = _co.groupby('season')['date'].max().to_dict()
_cl_odds_series = {t: (g['date'].tolist(), list(zip(g['cl_win'], g['rank'], g['season'])))
                   for t, g in _co.sort_values('date').groupby('team')}


def cl_odds_at(team, d):
    """(P(win the CL), rank among CL clubs) on date d, within that CL season."""
    s = _cl_odds_series.get(team)
    if not s:
        return None, None
    i = bisect.bisect_right(s[0], d) - 1
    if i < 0:
        return None, None
    p, rk, season = s[1][i]
    if season != _season_from_date(d) and d > _cl_last_date[season]:
        return None, None
    return round(float(p), 4), (None if pd.isna(rk) else int(rk))


def league_odds_at(team, league, d):
    """League odds (title, relegation, CL qualification, each with its league
    rank) and CL winner odds with rank, for a club on date d; Nones where it
    has none."""
    rk = lambda r: None if pd.isna(r) else int(r)
    cl = cl_odds_at(team, d)
    s = _league_odds_series.get((league, team))
    i = bisect.bisect_right(s[0], d) - 1 if s else -1
    if i < 0:
        return (None, None, None, None, None, None) + cl
    title, trk, releg, rrk, qual, qrk = s[1][i]
    q = None if pd.isna(qual) else round(float(qual), 4)
    return (round(float(title), 4), rk(trk), round(float(releg), 4), rk(rrk), q, rk(qrk)) + cl


# Per-team, per-season sorted record history.
# Keyed by (team, season); each value is a pair of parallel lists (dates, records)
# sorted by date so bisect_right gives O(log n) forward-fill for any snapshot date.
_rec_sorted = (
    all_g.groupby(['team', 'season', 'date'])['record']
    .last()
    .reset_index()
    .sort_values(['team', 'season', 'date'])
)
_rec_sorted['date_str'] = pd.to_datetime(_rec_sorted['date']).dt.strftime('%Y-%m-%d')
_rec_hist = {}
for key, grp in _rec_sorted.groupby(['team', 'season']):
    _rec_hist[key] = (list(grp['date_str']), list(grp['record']))

def record_as_of(team, season, snap_date_str):
    """Domestic W-D-L for team in season as of snap_date_str (forward-filled)."""
    entry = _rec_hist.get((team, season))
    if not entry:
        return '0-0-0'
    dates, recs = entry
    idx = bisect_right(dates, snap_date_str) - 1
    return recs[idx] if idx >= 0 else '0-0-0'

# Exact-date lookup for current standings (current season only)
record_by_team_date = {
    (team, dates[i]): recs[i]
    for (team, _season), (dates, recs) in _rec_hist.items()
    for i in range(len(dates))
}

# ZIDANE league rank: position within domestic league on each ranking snapshot
df['lg_rank'] = (
    df.groupby(['ranking_id', 'league'])['rank']
    .rank(method='min')
    .astype(int)
)

# ── 1. Current standings ─────────────────────────────────────────────────────
print("Writing current_standings.json...")
latest_id = int(df['ranking_id'].max())
latest = df[df['ranking_id'] == latest_id].sort_values('rank').copy()
latest_date = str(latest['date'].iloc[0])

standings_data = {
    'updated': latest_date,
    'teams': [
        {
            'rank':            int(r['rank']),
            'team':            r['team'],
            'league':          clean(r['league']),
            'rating':          round(float(r['rating']), 3),
            'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
            'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
            'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
            'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
            'record':          cur_records.get(r['team'], '0-0-0'),
            'games_played':    int(r['games_played']),
            'last_match':      clean(r['last_match']),
            'last_match_date': clean(r['last_match_date']),
            'domestic_finish': clean(r['domestic_finish']),
            'cl_finish':       clean(r['cl_finish']),
            'el_finish':       clean(r['el_finish']),
            'domestic_cup_finish': clean(r.get('domestic_cup_finish', '')),
            **dict(zip(_ODDS_FIELDS, league_odds_at(r['team'], clean(r['league']), r['date']))),
        }
        for _, r in latest.iterrows()
    ]
}

with open('docs/data/current_standings.json', 'w') as f:
    json.dump(standings_data, f, separators=(',', ':'))

# ── 2. GOAT table ─────────────────────────────────────────────────────────────
# Eligibility: must win the domestic league OR the Champions League this
# season. Domestic cup and Europa League do NOT qualify on their own. This
# filters out cluster-inflation entries - pre-2004 in particular still has
# years where one Big-5 league had a coordinated strong CL run and several
# of its mid-table teams' ratings inflated together. A "championship gate"
# keeps only the seasons that produced a real trophy lift.
#
# Warm-up exclusion (1992-93 → 1994-95) still applies - the rolling fakeronjan WLS
# window isn't fully populated in those seasons.
GOAT_WARMUP_SEASONS = {'1992-93', '1993-94', '1994-95'}
# EL/UEFA Cup data coverage starts partial in 2004-05 and is full from
# 2009-10 onward. Without EL games connecting CL non-participants, pre-2004
# regression has weak cross-league constraints and certain leagues inflate
# (Bordeaux 1998-99 = 2.614 vs Pep Barça 2010-11 = 1.98). The 2004-05
# cutoff threads the needle: surfaces Pep's Barça (2008-12) and ManUtd
# 2007-08 dynasty seasons while excluding the worst pre-EL cluster noise.
GOAT_FIRST_SEASON = '2004-05'
print("Writing goat_teams.json...")
eos = df[df['is_end_of_season'] == 1].copy()
eos = eos[~eos['season'].isin(GOAT_WARMUP_SEASONS)]
eos = eos[eos['season'] >= GOAT_FIRST_SEASON]
eos = eos[(eos['domestic_finish'] == 'Champion') | (eos['cl_finish'] == 'Champion')]

# End-of-season domestic record per (team, season) - used by GOAT and the
# Champions table. Built once here so both can share the lookup.
final_record_lookup = {
    (row['team'], row['season']): row['record']
    for _, row in (
        all_g.sort_values('date')
        .groupby(['team', 'season'])
        .last()
        .reset_index()[['team', 'season', 'record']]
        .iterrows()
    )
}

# Short / disrupted seasons. ZIDANE 2019-20 is the only meaningful entry
# (Ligue 1 cancellation noted prose-side; full per-league variants would be
# overkill for one season's complexity).
SHORT_SEASONS = {
    '2019-20': {
        'tag': 'COVID',
        'category': 'covid',
        'note': "COVID disrupted the 2019-20 European season. Premier League / La Liga / Serie A / Bundesliga finished their seasons behind closed doors (May-August 2020). Ligue 1 was the only major league to cancel outright -- only 27 of 38 matches played, PSG declared champion on points-per-game. UCL/UEL knockouts moved to single-site bubbles in Lisbon/Cologne in August.",
    },
}

def _goat_row(r, rank):
    return {
        'rank':            rank,
        'team':            r['team'],
        'season':          r['season'],
        'short_season':          r['season'] in SHORT_SEASONS,
        'short_season_tag':      SHORT_SEASONS.get(r['season'], {}).get('tag', ''),
        'short_season_category': SHORT_SEASONS.get(r['season'], {}).get('category', ''),
        'short_season_note':     SHORT_SEASONS.get(r['season'], {}).get('note', ''),
        'league':          clean(r['league']),
        'rating':          round(float(r['rating']), 3),
        'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
        'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
        'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
        'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
        'record':          final_record_lookup.get((r['team'], r['season']), '0-0-0'),
        'domestic_finish': clean(r['domestic_finish']),
        'cl_finish':       clean(r['cl_finish']),
        'el_finish':       clean(r['el_finish']),
        'domestic_cup_finish': clean(r.get('domestic_cup_finish', '')),
    }

# Three views off the same champion-gated pool (overall / offense / defense),
# MESSI-style: every row carries rating + rating_o + rating_d so the frontend can
# show the split and re-sort by metric; rank is positional to the active sort.
for _fname, _col in [('goat_teams.json', 'rating'), ('goat_teams_o.json', 'rating_o'), ('goat_teams_d.json', 'rating_d')]:
    _rows = eos.sort_values(_col, ascending=False).head(50).reset_index(drop=True)
    _payload = [_goat_row(r, i + 1) for i, (_, r) in enumerate(_rows.iterrows())]
    with open(f'docs/data/{_fname}', 'w') as f:
        json.dump(_payload, f, separators=(',', ':'))

# ── 3. Per-team JSON files (game days only) ───────────────────────────────────
print("Writing per-team JSON files...")
game_days = df[
    (df['is_game_day'] == 1)
    | (df['is_end_of_season'] == 1)
    | (df['is_domestic_final_day'] == 1)
    | (df['is_cl_final_day'] == 1)
].copy()

# CL participation per (team, season) - surfaced as `played_cl` per-row so the
# Team Summary 'End of Champions League' filter can hide teams that didn't play
# in CL that season (cl_finish is only populated for Champion/Runner-Up).
_cl_games = games_raw[games_raw['competition'] == 'Champions League']
_cl_participants = set(
    zip(_cl_games['home_team'], _cl_games['season'])
) | set(
    zip(_cl_games['away_team'], _cl_games['season'])
)
game_days['played_cl'] = [
    1 if (t, s) in _cl_participants else 0
    for t, s in zip(game_days['team'], game_days['season'])
]
game_days = game_days.sort_values(['team', 'season', 'date'])

all_teams = sorted(df['team'].unique())
teams_index = []

for team in all_teams:
    tdf = game_days[game_days['team'] == team]
    if len(tdf) == 0:
        continue

    league = clean(df[df['team'] == team]['league'].iloc[-1])
    team_slug = slug(team)
    teams_index.append({'name': team, 'league': league, 'slug': team_slug})

    seasons = {}
    for season, sdf in tdf.groupby('season'):
        played_cl = int(sdf['played_cl'].max()) if 'played_cl' in sdf.columns else 0
        seasons[season] = [
            {
                'date':              str(r['date']),
                'rating':            round(float(r['rating']), 3),
                'rank':              int(r['rank']),
                'lg_rank':           int(r['lg_rank']),
                'rating_o':          round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
                'rating_d':          round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
                'rank_o':            int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
                'rank_d':            int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
                'is_end_of_season':  int(r['is_end_of_season']),
                'is_cl_final_day':       int(r.get('is_cl_final_day', 0) or 0),
                'is_domestic_final_day': int(r.get('is_domestic_final_day', 0) or 0),
                'played_cl':         played_cl,
                'record':            record_as_of(team, season, str(r['date'])),
                'last_match':        clean(r['last_match']),
                'domestic_finish':   clean(r['domestic_finish']),
                'cl_finish':         clean(r['cl_finish']),
                'el_finish':         clean(r['el_finish']),
                'domestic_cup_finish': clean(r.get('domestic_cup_finish', '')),
                **dict(zip(_ODDS_FIELDS, league_odds_at(team, clean(r['league']), r['date']))),
            }
            for _, r in sdf.sort_values('date').iterrows()
        ]

    with open(f'docs/data/teams/{team_slug}.json', 'w') as f:
        json.dump({'team': team, 'league': league, 'seasons': seasons},
                  f, separators=(',', ':'))

teams_index.sort(key=lambda x: (x['league'], x['name']))
with open('docs/data/teams_index.json', 'w') as f:
    json.dump(teams_index, f, separators=(',', ':'))

# ── 4. Season standings files ─────────────────────────────────────────────────
print("Writing season standings files...")
os.makedirs('docs/data/seasons', exist_ok=True)

# Build notable date labels: date_str -> combined label string
notable = {}

def add_label(date_str, label):
    notable[date_str] = f"{notable[date_str]} · {label}" if date_str in notable else label

# End of each domestic league per season
for (comp, gseason), grp in games_dom.groupby(['competition', 'season']):
    if not season_is_complete(gseason):
        continue
    add_label(str(grp['date'].max().date()), f'End of {comp}')

# CL/EL finals
for comp, lbl in [('Champions League', 'CL Final'), ('Europa League', 'EL Final')]:
    euro_df = games_raw[
        (games_raw['competition'] == comp) &
        games_raw['comp_season'].notna() &
        (games_raw['comp_season'].str.strip() != '')
    ]
    for comp_season, grp in euro_df.groupby('comp_season'):
        if not season_is_complete(comp_season):
            continue
        add_label(str(grp['date'].max().date()), lbl)

# Group all ranking snapshots by snapshot date's season
snap_df = df.copy()
snap_df['snapshot_season'] = snap_df['date'].apply(date_to_season)

# COVID patch: every snapshot in August 2020 belongs to 2019-20.
# That month was the CL/EL bubble (Quarters → Final, Aug 12-23) plus the
# final Serie A matchday (Aug 1-2). No 2020-21 domestic season played that month.
snap_df.loc[
    snap_df['date'].apply(lambda d: d.year == 2020 and d.month == 8),
    'snapshot_season',
] = '2019-20'

all_seasons = sorted(snap_df['snapshot_season'].unique())

for season in all_seasons:
    sdf = snap_df[snap_df['snapshot_season'] == season]
    snapshots = []
    for ranking_id, rdf in sdf.groupby('ranking_id'):
        rdf = rdf.sort_values('rank')
        snap_date = str(rdf['date'].iloc[0])
        teams_snap = [
            {
                'rank':            int(r['rank']),
                'lg_rank':         int(r['lg_rank']),
                'team':            r['team'],
                'league':          clean(r['league']),
                'rating':          round(float(r['rating']), 3),
                'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
                'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
                'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
                'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
                'record':          record_as_of(r['team'], season, snap_date),
                'last_match':      clean(r['last_match']),
                'last_match_date': clean(r['last_match_date']),
                'domestic_finish': clean(r['domestic_finish']),
                'cl_finish':       clean(r['cl_finish']),
                'el_finish':       clean(r['el_finish']),
            'domestic_cup_finish': clean(r.get('domestic_cup_finish', '')),
            **dict(zip(_ODDS_FIELDS, league_odds_at(r['team'], clean(r['league']), rdf['date'].iloc[0]))),
            }
            for _, r in rdf.iterrows()
        ]
        snapshots.append({'date': snap_date, 'label': notable.get(snap_date), 'teams': teams_snap})

    snapshots.sort(key=lambda x: x['date'])
    with open(f'docs/data/seasons/{season}.json', 'w') as f:
        json.dump({'season': season, 'snapshots': snapshots}, f, separators=(',', ':'))

seasons_meta = {
    'seasons':    list(reversed(all_seasons)),
    'first_date': str(games_raw['date'].min().date()),
    'last_date':  str(games_raw['date'].max().date()),
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'disrupted_seasons': {
        s: {'tag': info['tag'], 'category': info['category'], 'note': info['note']}
        for s, info in SHORT_SEASONS.items()
    },
}
with open('docs/data/seasons_index.json', 'w') as f:
    json.dump(seasons_meta, f, separators=(',', ':'))

# ── 5. Champions table ────────────────────────────────────────────────────────
print("Writing champions.json...")

eos = df[df['is_end_of_season'] == 1].copy()

# final_record_lookup is defined alongside the GOAT block above and reused here.

# Domestic champion detection from raw game points.
# zidane.py merges domestic_finish before patching the season on CL-bubble EOS rows
# (Aug 2020 → 2019-20), so the domestic_finish column in the CSV is wrong for 2019-20.
# Computing from game standings is immune to that ordering bug.
#
# Serie A 2019-20 also extended into August 2020 (final matchday Aug 1-2), so those
# 10 games fall in '2020-21' by date_to_season. Override them back to '2019-20'.
games_dom_pts = games_dom.copy()
_sa_aug2020 = (
    (games_dom_pts['competition'] == 'Serie A') &
    (games_dom_pts['date'].dt.year == 2020) &
    (games_dom_pts['date'].dt.month == 8)
)
games_dom_pts.loc[_sa_aug2020, 'season'] = '2019-20'

_dpts_h = games_dom_pts[['season', 'competition', 'home_team', 'home_score', 'away_score']].copy()
_dpts_h['team'] = _dpts_h['home_team']
_dpts_h['pts']  = np.where(_dpts_h['home_score'] > _dpts_h['away_score'], 3,
                  np.where(_dpts_h['home_score'] == _dpts_h['away_score'], 1, 0))
_dpts_h['gd']   = _dpts_h['home_score'] - _dpts_h['away_score']

_dpts_a = games_dom_pts[['season', 'competition', 'away_team', 'home_score', 'away_score']].copy()
_dpts_a['team'] = _dpts_a['away_team']
_dpts_a['pts']  = np.where(_dpts_a['away_score'] > _dpts_a['home_score'], 3,
                  np.where(_dpts_a['home_score'] == _dpts_a['away_score'], 1, 0))
_dpts_a['gd']   = _dpts_a['away_score'] - _dpts_a['home_score']

dom_final_pts = (
    pd.concat([_dpts_h[['competition', 'season', 'team', 'pts', 'gd']],
               _dpts_a[['competition', 'season', 'team', 'pts', 'gd']]])
    .groupby(['competition', 'season', 'team'])[['pts', 'gd']].sum().reset_index()
)

def _dom_entry(team_name, finish_label, season_str):
    """Build a champion-table team dict from EOS data, overriding domestic_finish."""
    team_eos = eos[(eos['team'] == team_name) & (eos['season'] == season_str)]
    if team_eos.empty:
        return {'team': team_name, 'league': '', 'rating': None, 'rank': None, 'lg_rank': None,
                'record': final_record_lookup.get((team_name, season_str), '0-0-0'),
                'domestic_finish': finish_label, 'cl_finish': '', 'el_finish': '', 'domestic_cup_finish': ''}
    r = team_eos.iloc[0]
    return {
        'team':            team_name,
        'league':          clean(r['league']),
        'rating':          round(float(r['rating']), 3),
        'rank':            int(r['rank']),
        'lg_rank':         int(r['lg_rank']),
        'record':          final_record_lookup.get((team_name, season_str), '0-0-0'),
        'domestic_finish': finish_label,
        'cl_finish':       clean(r['cl_finish']),
        'el_finish':       clean(r['el_finish']),
        'domestic_cup_finish': clean(r.get('domestic_cup_finish', '')),
    }

def euro_team_dict(team, season):
    team_eos = eos[(eos['team'] == team) & (eos['season'] == season)]
    if team_eos.empty:
        return {'team': team, 'league': '', 'rating': None, 'rank': None, 'lg_rank': None, 'record': '0-0-0',
                'domestic_finish': '', 'cl_finish': '', 'el_finish': '', 'domestic_cup_finish': ''}
    row = team_eos.iloc[0]
    return {
        'team':             team,
        'league':           clean(row['league']),
        'rating':           round(float(row['rating']), 3),
        'rank':             int(row['rank']),
        'lg_rank':          int(row['lg_rank']),
        'record':           final_record_lookup.get((team, season), '0-0-0'),
        'domestic_finish':  clean(row['domestic_finish']),
        'cl_finish':        clean(row['cl_finish']),
        'el_finish':        clean(row['el_finish']),
        'domestic_cup_finish': clean(row.get('domestic_cup_finish', '')),
    }

champions = {}

# Domestic leagues - rank by final points from game data
for league in sorted(DOMESTIC_LEAGUES):
    entries = []
    league_pts = dom_final_pts[dom_final_pts['competition'] == league]
    for season in sorted(league_pts['season'].unique(), reverse=True):
        if not season_is_complete(season):
            continue
        # The league's own points-for-a-win and tiebreakers (zidane_rules).
        s_pts = ordered_table(games_dom_pts[(games_dom_pts['competition'] == league) &
                                            (games_dom_pts['season'] == season)], league, season)
        if len(s_pts) < 2:
            continue
        champ_name = s_pts.iloc[0]['team']
        ru_name    = s_pts.iloc[1]['team']
        entries.append({
            'season':    season,
            'champion':  _dom_entry(champ_name, 'Champion',  season),
            'runner_up': _dom_entry(ru_name,    'Runner-Up', season),
        })
    champions[league] = entries

# European cups
for comp, key in [('Champions League', 'Champions League'), ('Europa League', 'Europa League')]:
    euro_games = games_raw[
        (games_raw['competition'] == comp) &
        games_raw['comp_season'].notna() &
        (games_raw['comp_season'].str.strip() != '')
    ].copy()
    entries = []
    for comp_season in sorted(euro_games['comp_season'].str.strip().unique(), reverse=True):
        if not season_is_complete(comp_season):
            continue
        sdf      = euro_games[euro_games['comp_season'].str.strip() == comp_season]
        final    = sdf[sdf['date'] == sdf['date'].max()].iloc[-1]
        home, away = final['home_team'], final['away_team']
        hs, as_  = int(final['home_score']), int(final['away_score'])
        if hs > as_:
            champion, runner_up = home, away
        elif as_ > hs:
            champion, runner_up = away, home
        else:
            sw = final['shootout_winner']
            if pd.notna(sw) and str(sw).strip():
                champion  = str(sw).strip()
                runner_up = away if champion == home else home
            else:
                continue
        final_score = f"{hs}-{as_}"
        if hs == as_:
            final_score += " (pen)"
        entries.append({
            'season':      comp_season,
            'final_score': final_score,
            'champion':    euro_team_dict(champion,   comp_season),
            'runner_up':   euro_team_dict(runner_up,  comp_season),
        })
    champions[key] = entries

with open('docs/data/champions.json', 'w') as f:
    json.dump(champions, f, separators=(',', ':'))

print(f"Done. {len(teams_index)} teams, {len(standings_data['teams'])} in current standings.")
print(f"Wrote {len(all_seasons)} season files. Standings date: {latest_date}")

# ── Daily Matchups (docs/data/daily_matchups/) ───────────────────────────────
# Every Big-5 league match (1992-93 on) and Champions League match (2003-04
# on) of a day from the ratings going into it: home / draw / away
# probabilities, line, O/U, and each club's title, relegation, CL
# qualification (2024-25 on) or CL winner odds with a win, a draw, and a
# loss. Finished league and CL seasons are cached (daily_matchups.py); the
# live season previews only its next match day.
import daily_matchups

print("Writing daily_matchups/...")
_dm_ratings = pd.read_csv('zidane_ratings_final.csv.gz', usecols=['date', 'team', 'rating', 'rank', 'rating_o', 'rating_d'])
_dm_kick = {}
if os.path.exists('league_kickoffs.csv'):
    _k = pd.read_csv('league_kickoffs.csv')
    _dm_kick = {(pd.Timestamp(d), h, a): t for d, h, a, t in _k[['date', 'home_team', 'away_team', 'kickoff']].itertuples(index=False)}
_dm_lsched = pd.read_csv('league_schedule.csv') if os.path.exists('league_schedule.csv') else None
_dm_league, _dm_cur = daily_matchups.build_cached(_lo_games, _dm_ratings, _dm_lsched, _dm_kick)
_dm_all = daily_matchups.merge_by_season(_dm_league)
for _s, _days in daily_matchups.build_cl_cached(_lo_games, _dm_ratings, _sched, _dm_kick).items():
    _by = {d['date']: d['games'] for d in _dm_all.get(_s, [])}
    for _d in _days:
        _by.setdefault(_d['date'], []).extend(_d['games'])
    _dm_all[_s] = [{'date': d, 'games': g} for d, g in sorted(_by.items())]
_dm_all = {s: d for s, d in _dm_all.items() if d}
daily_matchups.add_juice(_dm_all, {s for s in _dm_all if s != _dm_cur})
os.makedirs('docs/data/daily_matchups', exist_ok=True)
for _s, _days in _dm_all.items():
    with open(f'docs/data/daily_matchups/{_s}.json', 'w') as f:
        json.dump({'season': _s, 'days': _days}, f, separators=(',', ':'))
with open('docs/data/daily_matchups/index.json', 'w') as f:
    json.dump({'seasons': sorted(_dm_all, reverse=True), 'live_season': _dm_cur}, f, separators=(',', ':'))
print(f"  {len(_dm_all)} seasons of daily matchups written")

# Rivalries: every Big-5 club pair, all competitions (league, cups, Europe)
import rivalries
print("Writing rivalries/...")
_rv_lg = games_raw[games_raw['competition'].isin(DOMESTIC_LEAGUES)]
rivalries.build(_dm_all, lambda team, season: team, slug, 'EURO', games=games_raw,
                clubs=sorted(set(_rv_lg['home_team']) | set(_rv_lg['away_team'])))
