# ============================================================
# ZIDANE - European Club Soccer Power Rankings
# Based on MESSI / LOGAN / OLANDIS architecture
# ============================================================

import os
import pandas as pd
import numpy as np
import requests
import io
import re
import time
from datetime import date
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

# Load .env (local dev). In GitHub Actions, env vars come from repo secrets.
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
if os.path.exists(_env_path):
    for _line in open(_env_path):
        if '=' in _line and not _line.strip().startswith('#'):
            _k, _v = _line.strip().split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# ============================================================
# PARAMETERS
# ============================================================

window_game_days = 200   # rolling window in game days (not calendar days)
margin_cap      = 4      # max goal margin fed into fakeronjan WLS
shootout_margin = 0.5    # margin assigned to a penalty shootout win
home_field_adv  = 0.5    # same as MESSI / OLANDIS
min_games       = 15     # minimum games in rolling window to appear in final output
od_off_share    = 0.5    # share of each match's home edge attributed to attack in
                         # the offense/defense split (the rest to defense)
od_goal_cap     = None   # optional per-side goal clip for the O/D lean only. Big-5
                         # leagues are fairly balanced, so raw goals are fine; left as
                         # a knob in case a lopsided cup tie distorts.

# Tournament weight multipliers (applied to date_weight at solver time).
# UCL is the only cross-league signal so it gets a boost; UEL/UECL stay 1.0x.
# Knockout games (R16+) carry even more signal -- these are the highest-stakes
# inter-league matchups. Knockout identification is via bracket walk (see
# label_ucl_knockout below) so it handles COVID 2019-20 Lisbon (Aug knockouts)
# and the 2024-25+ new format playoff round. Fleet consistency: MESSI
# continental = 1.5x, FORSBERG Olympics/WCoH = 1.5x.
UCL_GROUP_WEIGHT     = 1.5    # UCL group / league phase
UCL_KNOCKOUT_WEIGHT  = 2.0    # UCL knockout rounds (R16+, playoff round in new format)

# WLS: weights affect observation influence, not margin magnitude.
# Margin transform (cap=4) + per-game HCA are applied upstream in the
# data-prep step - solver just takes the pre-prepped adj_margin_home as input.

# Re-process the most recent N ranking_ids (game-days) on every run so late-
# arriving data is absorbed. Without this, the first cron after a game-day
# caches that snapshot and never re-ranks it even if more games for the same
# day land hours later (CL midweek matches are a classic offender).
RECOMPUTE_TAIL_DAYS = 7

# ============================================================
# DATA SOURCE CONFIGURATION
# ============================================================

CHAMPIONS_LEAGUE_BASE = 'https://raw.githubusercontent.com/openfootball/champions-league/master'

# Domestic leagues via football-data.co.uk (free CSVs, no key required)
# URL pattern: {FDCO_BASE}/{YYZZ}/{code}.csv  e.g. 1112/E0.csv for EPL 2011-12
# NOTE (2026-09-13): must be the bare apex domain, not www - football-data.co.uk
# now 302s every www. request to the apex, and load_domestic_fdco()'s
# allow_redirects=False (added to catch a real wrong-league redirect bug) can't
# tell that apart from a malicious redirect, so a www URL here silently drops
# every league's current-season data instead of erroring loudly.
FDCO_BASE = 'https://football-data.co.uk/mmz4281'
FDCO_LEAGUE_CODES = {
    'EPL':        'E0',
    'La Liga':    'SP1',
    'Bundesliga': 'D1',
    'Serie A':    'I1',
    'Ligue 1':    'F1',
}

# Historical backfill source: jalapic/engsoccerdata raw CSVs.
# Used for 1992-93 through 2010-11 (before openfootball/CL coverage and to
# extend domestic coverage further back than football-data.co.uk's 1994-95).
# Schema: Date, Season, home, visitor, FT, hgoal, vgoal, tier, ...
# "Season=1992" denotes the 1992-93 campaign (autumn-spring).
ENGSOCCERDATA_BASE = 'https://raw.githubusercontent.com/jalapic/engsoccerdata/master/data-raw'
ENGSOCCERDATA_FILES = {
    'EPL':        'england.csv',
    'La Liga':    'spain.csv',
    'Bundesliga': 'germany.csv',
    'Serie A':    'italy.csv',
    'Ligue 1':    'france.csv',
}

# Switchover: pre-LAST_LEGACY_SEASON_YEAR uses engsoccerdata, post uses
# football-data.co.uk + openfootball (the existing pipeline).
LAST_LEGACY_SEASON_YEAR = 2010   # 2010-11 is the last legacy season
FIRST_SEASON_YEAR       = 1992   # 1992-93: EPL rebrand + CL rebrand

# Domestic cup data sources (Phase 3). Each cup uses the most reliable source
# for each era. Wikipedia gap-fill for the historical pre-openfootball window
# is loaded from a separate static CSV (cups_historical.csv) - see
# scrape_domestic_cups.py.
OPENFOOTBALL_COUNTRY_BASE = 'https://raw.githubusercontent.com/openfootball'

# (cup_name, country_repo, filename, first_openfootball_season)
# first_openfootball_season is the earliest year openfootball *actually*
# has cup.txt for that country - anything earlier is loaded from
# cups_historical.csv (Wikipedia scrape) instead.
DOMESTIC_CUPS = [
    ('FA Cup',          'england',     'facup.txt',     2018),  # engsoccerdata covers pre-2018
    ('DFB-Pokal',       'deutschland', 'cup.txt',       2018),  # openfootball cup.txt only 2018-19+
    ('Copa del Rey',    'espana',      'cup.txt',       2020),  # openfootball cup.txt only 2020-21+
    ('Coppa Italia',    'italy',       'cup.txt',       2020),  # openfootball cup.txt only 2020-21+
    # Coupe de France: no openfootball data - pure Wikipedia scrape, see Phase 3b
]

# Dynamically compute the current season
_today = date.today()
_cur_start = _today.year if _today.month >= 8 else _today.year - 1

# Mock games (2026-12): 20% of a median club's full season of evidence in the window (E_full = 17.84
# weighted matches). See _solve_wls.
RIDGE_LAM = 3.568

def _solve_wls(window_df):
    """
    Homebrew weighted-least-squares fakeronjan WLS solver. Replaces rankit.

    Takes a window df with home_team, away_team, adj_margin_home (the
    HCA + cap pre-applied margin from home perspective), and date_weight.
    Returns DataFrame with columns: name, rating, rank.

    Margin transform + per-game HCA are applied UPSTREAM (since soccer
    has shootout-margin handling that must run before solver-time
    transforms). The solver just does WLS on the pre-prepped response
    variable. Mirrors the COBI port pattern.
    """
    teams = sorted(set(window_df["home_team"]) | set(window_df["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    X = np.zeros((n_games + 1, n_teams))
    y = np.zeros(n_games + 1)
    w = np.zeros(n_games + 1)

    adj_margin = window_df["adj_margin_home"].to_numpy(dtype=float)
    weights    = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team"].to_numpy()
    away_names = window_df["away_team"].to_numpy()

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[away_names[i]]] = -1.0

    y[:n_games] = adj_margin
    w[:n_games] = weights

    # Zero-sum constraint via high-weight extra row.
    X[-1, :] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    # Mock games (2026-12, the fleet's shortened-season damping): RIDGE_LAM mock matches per club that
    # pull it toward its own league's average in this window, not toward zero (zero-pulling erased most
    # of the gaps between leagues). Row: r_i - mean(r over club i's league) = 0, weight RIDGE_LAM. League
    # levels stay where the European matches put them.
    _lam = RIDGE_LAM
    if _lam > 0:
        _L = ['EPL', 'La Liga', 'Ligue 1', 'Serie A', 'Bundesliga']
        _lg = window_df[window_df['competition'].isin(_L)]
        _m = pd.concat([_lg[['grouped_date_id', 'home_team', 'competition']].rename(columns={'home_team': 't'}),
                        _lg[['grouped_date_id', 'away_team', 'competition']].rename(columns={'away_team': 't'})])
        _team_lg = _m.sort_values('grouped_date_id').groupby('t').competition.last().to_dict()
        _members = {}
        for _t, _c in _team_lg.items(): _members.setdefault(_c, []).append(team_idx[_t])
        P = np.zeros((n_teams, n_teams))
        for _t, _j in team_idx.items():
            P[_j, _j] = 1.0
            _c = _team_lg.get(_t)
            if _c is not None:
                for _k in _members[_c]: P[_j, _k] -= 1.0 / len(_members[_c])
        X = np.vstack([X, P]); y = np.concatenate([y, np.zeros(n_teams)]); w = np.concatenate([w, np.full(n_teams, _lam)])

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _solve_wls_od(window_df, off_share=0.5, goal_cap=None):
    """
    Offense/defense companion to _solve_wls on the same window. Splits team
    strength into an attacking rating (goals scored vs an average opponent) and
    a defending rating (goals conceded vs an average opponent).

    Each match contributes two goal half-equations, from the home perspective:
        home_O - away_D = home_goals - mu - hfa * off_share
        away_O - home_D = away_goals - mu + hfa * (1 - off_share)
    where mu is the window mean goals per team per match, so attack and defense
    are each centered on zero, and the per-match hfa is split between the two
    sides by off_share.

    Parameter layout: [O_1..O_n, D_1..D_n], pinned by two zero-sum rows. A
    higher rating_o means more goals scored than an average team would; a higher
    rating_d means fewer conceded. A team's net contribution to goal margin is
    rating_o + rating_d.

    The raw O/D level is NOT calibrated here. The caller re-anchors rating_o +
    rating_d to the single-solve rating, so the cap and shootout handling carry
    through; only the attack-vs-defense lean (rating_o - rating_d) comes from
    this solve. goal_cap, when set, clips each side's goals before the fit.
    """
    teams = sorted(set(window_df["home_team"]) | set(window_df["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_goals = window_df["home_score_int"].to_numpy(dtype=float)
    away_goals = window_df["away_score_int"].to_numpy(dtype=float)
    if goal_cap is not None:
        home_goals = np.clip(home_goals, 0, goal_cap)
        away_goals = np.clip(away_goals, 0, goal_cap)
    hfa        = window_df["hfa"].to_numpy(dtype=float)
    weights    = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team"].to_numpy()
    away_names = window_df["away_team"].to_numpy()

    mu = (home_goals.sum() + away_goals.sum()) / (2 * n_games)
    off = float(off_share)
    deff = 1.0 - off

    # 2 rows per match + 2 zero-sum constraint rows.
    X = np.zeros((2 * n_games + 2, 2 * n_teams))
    y = np.zeros(2 * n_games + 2)
    w = np.zeros(2 * n_games + 2)

    for i in range(n_games):
        h = team_idx[home_names[i]]
        a = team_idx[away_names[i]]
        # home_O - away_D = home_goals - mu - hfa*off
        X[2*i,     h]           =  1.0
        X[2*i,     n_teams + a] = -1.0
        y[2*i]                  = home_goals[i] - mu - hfa[i] * off
        w[2*i]                  = weights[i]
        # away_O - home_D = away_goals - mu + hfa*deff
        X[2*i + 1, a]           =  1.0
        X[2*i + 1, n_teams + h] = -1.0
        y[2*i + 1]              = away_goals[i] - mu + hfa[i] * deff
        w[2*i + 1]              = weights[i]

    # Zero-sum on offense, then on defense.
    X[-2, :n_teams] = 1.0
    w[-2] = 1.0e8
    X[-1, n_teams:] = 1.0
    w[-1] = 1.0e8

    # Mock games, offense/defense: the same league pull on attack and on defense.
    _lam = RIDGE_LAM
    if _lam > 0:
        _L = ['EPL', 'La Liga', 'Ligue 1', 'Serie A', 'Bundesliga']
        _lg = window_df[window_df['competition'].isin(_L)]
        _m = pd.concat([_lg[['grouped_date_id', 'home_team', 'competition']].rename(columns={'home_team': 't'}),
                        _lg[['grouped_date_id', 'away_team', 'competition']].rename(columns={'away_team': 't'})])
        _team_lg = _m.sort_values('grouped_date_id').groupby('t').competition.last().to_dict()
        _members = {}
        for _t, _c in _team_lg.items(): _members.setdefault(_c, []).append(team_idx[_t])
        P = np.zeros((n_teams, n_teams))
        for _t, _j in team_idx.items():
            P[_j, _j] = 1.0
            _c = _team_lg.get(_t)
            if _c is not None:
                for _k in _members[_c]: P[_j, _k] -= 1.0 / len(_members[_c])
        Z = np.zeros_like(P)
        X = np.vstack([X, np.hstack([P, Z]), np.hstack([Z, P])]); y = np.concatenate([y, np.zeros(2 * n_teams)])
        w = np.concatenate([w, np.full(2 * n_teams, _lam)])

    sqrt_w = np.sqrt(w)
    sol, *_ = np.linalg.lstsq(X * sqrt_w[:, None], y * sqrt_w, rcond=None)

    return pd.DataFrame({
        "name":     teams,
        "rating_o": sol[:n_teams],
        "rating_d": sol[n_teams:],
    })


def label_ucl_knockout(df):
    """Add an `is_ucl_knockout` flag to UCL games via bracket walk.

    For each completed UCL season we identify the FINAL as the chronologically
    last UCL game, then walk backwards through rounds (SF, QF, R16, playoff)
    by finding each round-team's previous opponent in the post-group window.
    All games between paired teams (outside Sep-Jan, which spans every era's
    group / league phase) are marked as knockout.

    Robust to:
    - COVID 2019-20 Lisbon (QF/SF/F + half of R16 second legs in Aug 2020)
    - 2024-25+ new format with knockout playoff round between league phase
      and R16
    - Old single-group-stage formats (1992-93 onward)

    The current in-progress season (no final played yet) falls back to a
    calendar heuristic (months 2-6 = knockout) because the walk needs a
    final to anchor on.
    """
    df = df.copy()
    df['is_ucl_knockout'] = False
    ucl_mask = df['competition'] == 'Champions League'
    if not ucl_mask.any():
        return df

    # Sep-Jan covers every era's group / league phase. No UCL knockout game has
    # ever been played in those months in any format.
    PRE_KNOCKOUT_MONTHS = {9, 10, 11, 12, 1}
    max_data_date = df['date'].max()

    for season in df.loc[ucl_mask, 'comp_season'].dropna().unique():
        s_mask = ucl_mask & (df['comp_season'] == season)
        s = df[s_mask].sort_values('date')
        if len(s) < 5:
            continue

        # In-progress current season: fall back to calendar heuristic.
        if (max_data_date - s['date'].max()) < pd.Timedelta(days=21):
            df.loc[s_mask & df['date'].dt.month.isin({2, 3, 4, 5, 6}), 'is_ucl_knockout'] = True
            continue

        final_game = s.iloc[-1]
        knockout_idx = {final_game.name}
        current_round = {final_game['home_team'], final_game['away_team']}

        # Up to 6 rounds of walk-back (SF, QF, R16, playoff in new format,
        # plus safety margin for any future format).
        for _ in range(6):
            new_round_teams, new_round_idx = set(), set()
            for team in current_round:
                team_games = s[
                    ((s['home_team'] == team) | (s['away_team'] == team)) &
                    (~s.index.isin(knockout_idx)) &
                    (~s['date'].dt.month.isin(PRE_KNOCKOUT_MONTHS))
                ].sort_values('date', ascending=False)
                prev_opp = None
                for _, g in team_games.iterrows():
                    o = g['away_team'] if g['home_team'] == team else g['home_team']
                    if o not in current_round:
                        prev_opp = o
                        break
                if prev_opp is None:
                    continue
                new_round_teams.add(prev_opp)
                pair_mask = s_mask & (
                    ((df['home_team'] == team) & (df['away_team'] == prev_opp)) |
                    ((df['home_team'] == prev_opp) & (df['away_team'] == team))
                ) & ~df['date'].dt.month.isin(PRE_KNOCKOUT_MONTHS)
                new_round_idx |= set(df[pair_mask].index)
            if not new_round_teams:
                break
            knockout_idx |= new_round_idx
            current_round |= new_round_teams

        df.loc[list(knockout_idx), 'is_ucl_knockout'] = True

    return df


def make_season(start_year):
    return f"{start_year}-{str(start_year + 1)[-2:]}"

ALL_SEASONS = [make_season(y) for y in range(FIRST_SEASON_YEAR, _cur_start + 1)]

# ============================================================
# TEAM NAME NORMALIZATION
# ============================================================
# The EL .txt files use names like "Manchester United (ENG)" or "Man United".
# The domestic JSON files use names like "Manchester United FC".
# This dict maps every known variant → one canonical name.
# Populate after first data pull by inspecting mismatches.

TEAM_NAME_MAP = {
    # ====================================================================
    # ENGLAND - football-data.co.uk uses short names; canonical = full FC
    # ====================================================================
    'Arsenal':                          'Arsenal FC',
    'Aston Villa':                      'Aston Villa FC',
    'Blackburn':                        'Blackburn Rovers FC',
    'Bolton':                           'Bolton Wanderers FC',
    'Bournemouth':                      'AFC Bournemouth',
    'Brentford':                        'Brentford FC',
    'Brighton':                         'Brighton & Hove Albion FC',
    'Brighton & Hove Albion':           'Brighton & Hove Albion FC',
    'Burnley':                          'Burnley FC',
    'Cardiff':                          'Cardiff City FC',
    'Chelsea':                          'Chelsea FC',
    'Coventry':                         'Coventry City FC',
    'Crystal Palace':                   'Crystal Palace FC',
    'Everton':                          'Everton FC',
    'Fulham':                           'Fulham FC',
    'Hull':                             'Hull City AFC',
    'Ipswich':                          'Ipswich Town FC',
    'Leeds':                            'Leeds United FC',
    'Leicester':                        'Leicester City FC',
    'Leicester City':                   'Leicester City FC',
    'Liverpool':                        'Liverpool FC',
    'Luton':                            'Luton Town FC',
    'Man City':                         'Manchester City FC',
    'Manchester City':                  'Manchester City FC',
    'Man United':                       'Manchester United FC',
    'Manchester United':                'Manchester United FC',
    'Middlesbrough':                    'Middlesbrough FC',
    'Newcastle':                        'Newcastle United FC',
    'Newcastle United':                 'Newcastle United FC',
    'Norwich':                          'Norwich City FC',
    'Norwich City':                     'Norwich City FC',
    "Nott'm Forest":                    'Nottingham Forest FC',
    'QPR':                              'Queens Park Rangers FC',
    'Reading':                          'Reading FC',
    'Sheffield United':                 'Sheffield United FC',
    'Southampton':                      'Southampton FC',
    'Stoke':                            'Stoke City FC',
    'Sunderland':                       'Sunderland AFC',
    'Swansea':                          'Swansea City AFC',
    'Tottenham':                        'Tottenham Hotspur FC',
    'Tottenham Hotspur':                'Tottenham Hotspur FC',
    'Watford':                          'Watford FC',
    'West Brom':                        'West Bromwich Albion FC',
    'West Bromwich Albion':             'West Bromwich Albion FC',
    'West Ham':                         'West Ham United FC',
    'West Ham United':                  'West Ham United FC',
    'Wigan':                            'Wigan Athletic FC',
    'Wolves':                           'Wolverhampton Wanderers FC',
    'Wolverhampton Wanderers':          'Wolverhampton Wanderers FC',

    # ====================================================================
    # SPAIN - fdco uses English abbreviations; canonical = full Spanish name
    # ====================================================================
    'Alaves':                           'Deportivo Alavés',
    'CD Alavés':                        'Deportivo Alavés',
    'Almeria':                          'UD Almería',
    'Ath Bilbao':                       'Athletic Club de Bilbao',
    'Athletic Club':                    'Athletic Club de Bilbao',
    'Atl. Madrid':                      'Club Atlético de Madrid',
    'Ath Madrid':                       'Club Atlético de Madrid',
    'Atletico Madrid':                  'Club Atlético de Madrid',
    'Atlético Madrid':                  'Club Atlético de Madrid',
    'Atletico de Madrid':               'Club Atlético de Madrid',
    'Barcelona':                        'FC Barcelona',
    'Betis':                            'Real Betis Balompié',
    'Real Betis':                       'Real Betis Balompié',
    'Cadiz':                            'Cádiz CF',
    'Celta':                            'RC Celta de Vigo',
    'RC Celta':                         'RC Celta de Vigo',
    'Celta Vigo':                       'RC Celta de Vigo',
    'Eibar':                            'SD Eibar',
    'Elche':                            'Elche CF',
    'Espanol':                          'RCD Espanyol de Barcelona',
    'Espanyol':                         'RCD Espanyol de Barcelona',
    'Espanyol Barcelona':               'RCD Espanyol de Barcelona',
    'Getafe':                           'Getafe CF',
    'Girona':                           'Girona FC',
    'Granada':                          'Granada CF',
    'Las Palmas':                       'UD Las Palmas',
    'Leganes':                          'CD Leganés',
    'Levante':                          'Levante UD',
    'Malaga':                           'Málaga CF',
    'Mallorca':                         'RCD Mallorca',
    'Osasuna':                          'CA Osasuna',
    'Real Madrid':                      'Real Madrid CF',
    'Santander':                        'Racing de Santander',
    'Sevilla':                          'Sevilla FC',
    'Sociedad':                         'Real Sociedad de Fútbol',
    'Real Sociedad':                    'Real Sociedad de Fútbol',
    'Sp Gijon':                         'Sporting de Gijón',
    'Valencia':                         'Valencia CF',
    'Valladolid':                       'Real Valladolid CF',
    'Real Valladolid':                  'Real Valladolid CF',
    'Vallecano':                        'Rayo Vallecano de Madrid',
    'Rayo Vallecano':                   'Rayo Vallecano de Madrid',
    'Villarreal':                       'Villarreal CF',
    'Zaragoza':                         'Real Zaragoza',

    # ====================================================================
    # GERMANY - fdco uses German short names
    # ====================================================================
    'Augsburg':                         'FC Augsburg',
    'Bayern Munich':                    'FC Bayern München',
    'Bayern München':                   'FC Bayern München',
    'Bayer Leverkusen':                 'Bayer 04 Leverkusen',
    'Leverkusen':                       'Bayer 04 Leverkusen',
    'Bochum':                           'VfL Bochum 1848',
    'Braunschweig':                     'Eintracht Braunschweig',
    'Darmstadt':                        'SV Darmstadt 98',
    'Dortmund':                         'Borussia Dortmund',
    'Borussia Dortmund':                'Borussia Dortmund',
    'Ein Frankfurt':                    'Eintracht Frankfurt',
    'Eintracht Frankfurt':              'Eintracht Frankfurt',
    'FC Koln':                          '1. FC Köln',
    'Fortuna Dusseldorf':               'Fortuna Düsseldorf',
    'Freiburg':                         'SC Freiburg',
    'Hamburg':                          'Hamburger SV',
    'Hannover':                         'Hannover 96',
    'Heidenheim':                       '1. FC Heidenheim 1846',
    'Hertha':                           'Hertha BSC',
    'Hoffenheim':                       'TSG 1899 Hoffenheim',
    '1899 Hoffenheim':                  'TSG 1899 Hoffenheim',
    'Kaiserslautern':                   '1. FC Kaiserslautern',
    "M'gladbach":                       'Borussia Mönchengladbach',
    'Bor. Mönchengladbach':             'Borussia Mönchengladbach',
    'Borussia Mönchengladbach':         'Borussia Mönchengladbach',
    'Mainz':                            '1. FSV Mainz 05',
    'Nurnberg':                         '1. FC Nürnberg',
    'Paderborn':                        'SC Paderborn 07',
    'RB Leipzig':                       'RB Leipzig',
    'Schalke 04':                       'FC Schalke 04',
    'Stuttgart':                        'VfB Stuttgart',
    'Union Berlin':                     '1. FC Union Berlin',
    'Werder Bremen':                    'SV Werder Bremen',
    'Wolfsburg':                        'VfL Wolfsburg',

    # ====================================================================
    # ITALY - fdco uses short/common names
    # ====================================================================
    'Atalanta':                         'Atalanta BC',
    'Bologna':                          'Bologna FC 1909',
    'Bologna FC':                       'Bologna FC 1909',
    'Brescia':                          'Brescia Calcio',
    'Cagliari':                         'Cagliari Calcio',
    'Catania':                          'Calcio Catania',
    'Cesena':                           'AC Cesena',
    'Chievo':                           'AC ChievoVerona',
    'Empoli':                           'Empoli FC',
    'Fiorentina':                       'ACF Fiorentina',
    'Frosinone':                        'Frosinone Calcio',
    'Genoa':                            'Genoa CFC',
    'Hellas Verona':                    'Hellas Verona FC',
    'Verona':                           'Hellas Verona FC',
    'Inter':                            'FC Internazionale Milano',
    'Inter Milan':                      'FC Internazionale Milano',
    'Internazionale':                   'FC Internazionale Milano',
    'Juventus':                         'Juventus FC',
    'Lazio':                            'SS Lazio',
    'Lazio Roma':                       'SS Lazio',
    'Lecce':                            'US Lecce',
    'Livorno':                          'AS Livorno Calcio',
    'Milan':                            'AC Milan',
    'Monza':                            'AC Monza',
    'Napoli':                           'SSC Napoli',
    'Novara':                           'Novara Calcio',
    'Palermo':                          'US Città di Palermo',
    'Parma':                            'Parma Calcio 1913',
    'Parma FC':                         'Parma Calcio 1913',
    'Roma':                             'AS Roma',
    'Salernitana':                      'US Salernitana 1919',
    'Sampdoria':                        'UC Sampdoria',
    'Sassuolo':                         'US Sassuolo Calcio',
    'Sassuolo Calcio':                  'US Sassuolo Calcio',
    'Siena':                            'AC Siena',
    'Spal':                             'SPAL',
    'Torino':                           'Torino FC',
    'Udinese':                          'Udinese Calcio',

    # ====================================================================
    # FRANCE - fdco uses short names
    # ====================================================================
    'Ajaccio':                          'AC Ajaccio',
    'Amiens':                           'Amiens SC',
    'Angers':                           'Angers SCO',
    'Auxerre':                          'AJ Auxerre',
    'Bastia':                           'SC Bastia',
    'Bordeaux':                         'FC Girondins de Bordeaux',
    'Brest':                            'Stade Brestois 29',
    'Caen':                             'Stade Malherbe Caen',
    'Clermont':                         'Clermont Foot 63',
    'Dijon':                            'Dijon FCO',
    'Evian Thonon Gaillard':            'Evian Thonon Gaillard FC',
    'Guingamp':                         'En Avant de Guingamp',
    'Le Havre':                         'Le Havre AC',
    'Lens':                             'Racing Club de Lens',
    'RC Lens':                          'Racing Club de Lens',
    'Lille':                            'Lille OSC',
    'Lorient':                          'FC Lorient',
    'Lyon':                             'Olympique Lyonnais',
    'Olympique Lyon':                   'Olympique Lyonnais',
    'Marseille':                        'Olympique de Marseille',
    'Olympique Marseille':              'Olympique de Marseille',
    'Metz':                             'FC Metz',
    'Monaco':                           'AS Monaco FC',
    'AS Monaco':                        'AS Monaco FC',
    'Montpellier':                      'Montpellier HSC',
    'Nancy':                            'AS Nancy-Lorraine',
    'Nantes':                           'FC Nantes',
    'Nice':                             'OGC Nice',
    'Nimes':                            'Nîmes Olympique',
    'Paris SG':                         'Paris Saint-Germain FC',
    'Paris Saint-Germain':              'Paris Saint-Germain FC',
    'PSG':                              'Paris Saint-Germain FC',
    'Reims':                            'Stade de Reims',
    'Rennes':                           'Stade Rennais FC 1901',
    'Stade Rennais':                    'Stade Rennais FC 1901',
    'Sochaux':                          'FC Sochaux-Montbéliard',
    'St Etienne':                       'AS Saint-Étienne',
    'Strasbourg':                       'RC Strasbourg Alsace',
    'RC Strasbourg':                    'RC Strasbourg Alsace',
    'Toulouse':                         'Toulouse FC',
    'Valenciennes':                     'Valenciennes FC',

    # ====================================================================
    # EUROPEAN (non-top-5, appear in CL/EL - cross-league calibration)
    # ====================================================================
    'Crvena Zvezda':                    'FK Crvena Zvezda',
    'Dinamo Zagreb':                    'GNK Dinamo Zagreb',
    'Feyenoord':                        'Feyenoord Rotterdam',
    'Galatasaray':                      'Galatasaray SK',
    'PAE Olympiakos SFP':               'Olympiakos Piraeus',
    'PSV':                              'PSV Eindhoven',
    'Qarabağ Ağdam FK':                 'Qarabağ FK',
    'RB Salzburg':                      'FC Red Bull Salzburg',
    'Shakhtar Donetsk':                 'FK Shakhtar Donetsk',
    'SL Benfica':                       'Sport Lisboa e Benfica',
    'Slavia Praha':                     'SK Slavia Praha',
    'Sporting Braga':                   'Sporting Clube de Braga',
    'Sporting CP':                      'Sporting Clube de Portugal',
    'Sturm Graz':                       'SK Sturm Graz',
    'Union Saint-Gilloise':             'Royale Union Saint-Gilloise',

    # ====================================================================
    # HISTORICAL - engsoccerdata name variants (1992-93 → 2010-11)
    # Map any engsoccerdata variant to the same canonical used post-2011 so
    # teams that span both eras don't appear as duplicates in standings/output.
    # Defunct top-flight teams get a canonical name in the prevailing local
    # convention.
    # ====================================================================

    # England (engsoccerdata uses common names without "FC")
    'Barnsley':                         'Barnsley FC',
    'Birmingham City':                  'Birmingham City FC',
    'Blackburn Rovers':                 'Blackburn Rovers FC',
    'Blackpool':                        'Blackpool FC',
    'Bolton Wanderers':                 'Bolton Wanderers FC',
    'Bradford City':                    'Bradford City AFC',
    'Charlton Athletic':                'Charlton Athletic FC',
    'Coventry City':                    'Coventry City FC',
    'Derby County':                     'Derby County FC',
    'Hull City':                        'Hull City AFC',
    'Ipswich Town':                     'Ipswich Town FC',
    'Leeds United':                     'Leeds United FC',
    'Nottingham Forest':                'Nottingham Forest FC',
    'Oldham Athletic':                  'Oldham Athletic AFC',
    'Portsmouth':                       'Portsmouth FC',
    'Queens Park Rangers':              'Queens Park Rangers FC',
    'Sheffield Wednesday':              'Sheffield Wednesday FC',
    'Stoke City':                       'Stoke City FC',
    'Swindon Town':                     'Swindon Town FC',
    'Wigan Athletic':                   'Wigan Athletic FC',
    'Wimbledon':                        'Wimbledon FC',

    # Spain (engsoccerdata mixes accented and English-stripped variants)
    'Athletic Bilbao':                  'Athletic Club de Bilbao',
    'Cadiz CF':                         'Cádiz CF',
    'CD Logrones':                      'CD Logroñés',
    'CD Numancia':                      'CD Numancia',
    'CF Extremadura':                   'CF Extremadura',
    'CP Merida':                        'CP Mérida',
    'Dep. A Coruna':                    'Deportivo de La Coruña',
    'La Coruna':                        'Deportivo de La Coruña',
    'Deportivo La Coruna':              'Deportivo de La Coruña',
    'Gimnastic':                        'Gimnàstic de Tarragona',
    'Hercules CF':                      'Hércules CF',
    'Malaga CF':                        'Málaga CF',
    'Racing Santander':                 'Racing de Santander',
    'SD Compostela':                    'SD Compostela',
    'Sporting Gijon':                   'Sporting de Gijón',
    'UD Almeria':                       'UD Almería',
    'UD Salamanca':                     'UD Salamanca',
    'UE Lleida':                        'UE Lleida',
    'Xerez CD':                         'Xerez CD',

    # Germany (engsoccerdata has a unique style with "1." prefix and no umlauts)
    '1. FC Koln':                       '1. FC Köln',
    '1. FC Nurnberg':                   '1. FC Nürnberg',
    '1. FC Saarbrucken':                '1. FC Saarbrücken',
    'Bayer 05 Uerdingen':               'KFC Uerdingen 05',
    'Bayern Munchen':                   'FC Bayern München',
    'Bor. Monchengladbach':             'Borussia Mönchengladbach',
    'TSV 1860 Munchen':                 'TSV 1860 München',
    'VfL Bochum':                       'VfL Bochum 1848',

    # Italy (engsoccerdata sometimes prefixes; sometimes uses old names)
    'Bologna FC':                       'Bologna FC 1909',
    'Chievo Verona':                    'AC ChievoVerona',
    'Inter':                            'FC Internazionale Milano',
    'Lazio Roma':                       'SS Lazio',
    'Parma AC':                         'Parma Calcio 1913',
    'US Palermo':                       'US Città di Palermo',

    # France
    'AS Monaco':                        'AS Monaco FC',
    'AS Nancy':                         'AS Nancy-Lorraine',
    'AS Saint-Etienne':                 'AS Saint-Étienne',
    'ATAC Troyes':                      'ESTAC Troyes',
    'EA Guingamp':                      'En Avant de Guingamp',
    'FC Sochaux':                       'FC Sochaux-Montbéliard',
    'Girondins Bordeaux':               'FC Girondins de Bordeaux',
    'Nimes Olympique':                  'Nîmes Olympique',
    'SM Caen':                          'Stade Malherbe Caen',
    'Stade Brest':                      'Stade Brestois 29',
    'Stade Rennes':                     'Stade Rennais FC 1901',

    # Champions League - engsoccerdata variants
    'AFC Ajax':                         'AFC Ajax',
    'Bayern Munich':                    'FC Bayern München',
    'Crvena Zvezda':                    'FK Crvena Zvezda',
    'CSKA Moskva':                      'PFC CSKA Moskva',
    'Dinamo Bucuresti':                 'FC Dinamo București',
    'Dinamo Kiev':                      'FC Dynamo Kyiv',
    'Dinamo Moskva':                    'FC Dynamo Moscow',
    'Dynamo Kyiv':                      'FC Dynamo Kyiv',
    'FC Porto':                         'FC Porto',
    'Grasshoppers Zurich':              'Grasshopper Club Zürich',
    'Kobenhavn':                        'FC København',
    'Lazio':                            'SS Lazio',
    'Lokomotiv Moskva':                 'FC Lokomotiv Moscow',
    'Olympiacos':                       'Olympiakos Piraeus',
    'Panathinaikos':                    'Panathinaikos FC',
    'Partizan Belgrade':                'FK Partizan',
    'Rangers':                          'Rangers FC',
    'Rapid Bucuresti':                  'FC Rapid București',
    'Rapid Wien':                       'SK Rapid Wien',
    'Schalke 04':                       'FC Schalke 04',
    'Sevilla':                          'Sevilla FC',
    'Spartak Moskva':                   'FC Spartak Moscow',
    'Steaua Bucuresti':                 'FCSB',
    'Twente':                           'FC Twente',
    'Valencia CF':                      'Valencia CF',
    'Villarreal':                       'Villarreal CF',
    'Vitoria Guimaraes':                'Vitória SC',
    'Werder Bremen':                    'SV Werder Bremen',
    'Zenit St. Petersburg':             'FC Zenit Saint Petersburg',
    'sc Heerenveen':                    'sc Heerenveen',

    # ====================================================================
    # WIKIPEDIA - UEFA Cup / Europa League name variants (Phase 2 backfill)
    # Wikipedia generally uses common short names ("Ajax", "Benfica") rather
    # than the full club name. These map to the same canonical we use
    # everywhere else so teams aren't double-counted.
    # ====================================================================

    # England (Wikipedia variants)
    'Aberdeen':                         'Aberdeen FC',
    'Birmingham City':                  'Birmingham City FC',
    'Celtic':                           'Celtic FC',
    'Charlton Athletic':                'Charlton Athletic FC',
    'Dundalk':                          'Dundalk FC',
    'Fulham':                           'Fulham FC',
    'Heart of Midlothian':              'Heart of Midlothian FC',
    'Hibernian':                        'Hibernian FC',
    'Sligo Rovers':                     'Sligo Rovers FC',

    # Spain
    'Atlético Madrid':                  'Club Atlético de Madrid',
    'Deportivo La Coruña':              'Deportivo de La Coruña',
    'Espanyol':                         'RCD Espanyol de Barcelona',
    'Málaga':                           'Málaga CF',
    'Mallorca':                         'RCD Mallorca',
    'Real Betis':                       'Real Betis Balompié',
    'Real Sociedad':                    'Real Sociedad de Fútbol',

    # Germany
    'TSG Hoffenheim':                   'TSG 1899 Hoffenheim',
    'Mainz 05':                         '1. FSV Mainz 05',

    # Italy
    'Inter Milan':                      'FC Internazionale Milano',
    'Milan':                            'AC Milan',

    # France
    'Bordeaux':                         'FC Girondins de Bordeaux',
    'Saint-Étienne':                    'AS Saint-Étienne',

    # Netherlands
    'AZ':                               'AZ Alkmaar',
    'ADO Den Haag':                     'ADO Den Haag',
    'Ajax':                             'AFC Ajax',
    'Heerenveen':                       'sc Heerenveen',
    'Roda JC':                          'Roda JC',
    'Twente':                           'FC Twente',
    'Vitesse':                          'Vitesse Arnhem',
    'Willem II':                        'Willem II',

    # Belgium / Switzerland / Austria / Portugal
    'Anderlecht':                       'RSC Anderlecht',
    'Antwerp':                          'Royal Antwerp FC',
    'Brugge':                           'Club Brugge',
    'Club Brugge KV':                   'Club Brugge',
    'Genk':                             'KRC Genk',
    'Gent':                             'KAA Gent',
    'Standard Liège':                   'Standard Liège',
    'Beveren':                          'KSK Beveren',
    'Lokeren':                          'KSC Lokeren',
    'Mechelen':                         'KV Mechelen',
    'Mouscron':                         'Excelsior Mouscron',
    'Westerlo':                         'KVC Westerlo',
    'Charleroi':                        'Sporting Charleroi',
    'Zulte Waregem':                    'SV Zulte Waregem',
    'Lierse':                           'Lierse SK',
    'Young Boys':                       'BSC Young Boys',
    'Basel':                            'FC Basel',
    'Sion':                             'FC Sion',
    'Zürich':                           'FC Zürich',
    'Servette':                         'Servette FC',
    'St. Gallen':                       'FC St. Gallen',
    'Thun':                             'FC Thun',
    'Luzern':                           'FC Luzern',
    'Grasshopper':                      'Grasshopper Club Zürich',
    'Sturm Graz':                       'SK Sturm Graz',
    'Austria Wien':                     'Austria Wien',
    'Rapid Wien':                       'SK Rapid Wien',
    'Red Bull Salzburg':                'FC Red Bull Salzburg',
    'Salzburg':                         'FC Red Bull Salzburg',
    'LASK':                             'LASK',
    'Mattersburg':                      'SV Mattersburg',
    'Ried':                             'SV Ried',
    'Pasching':                         'SV Pasching',
    'Wolfsberger AC':                   'Wolfsberger AC',
    'Benfica':                          'Sport Lisboa e Benfica',
    'Porto':                            'FC Porto',
    'Sporting':                         'Sporting Clube de Portugal',
    'Sporting CP':                      'Sporting Clube de Portugal',
    'Braga':                            'Sporting Clube de Braga',
    'Vitória de Guimarães':             'Vitória SC',
    'Vitória SC':                       'Vitória SC',
    'Marítimo':                         'CS Marítimo',
    'Nacional':                         'CD Nacional',
    'Boavista':                         'Boavista FC',
    'Belenenses':                       'CF Os Belenenses',
    'Paços de Ferreira':                'FC Paços de Ferreira',
    'Académica':                        'Académica de Coimbra',
    'Penafiel':                         'FC Penafiel',
    'Estrela da Amadora':               'CF Estrela da Amadora',
    'Beira-Mar':                        'SC Beira-Mar',
    'Leiria':                           'União de Leiria',

    # Greece
    'AEK Athens':                       'AEK Athens',
    'Aris':                             'Aris Thessaloniki',
    'Panathinaikos':                    'Panathinaikos FC',
    'PAOK':                             'PAOK',
    'Olympiakos':                       'Olympiakos Piraeus',
    'Panionios':                        'Panionios',
    'Atromitos':                        'Atromitos',
    'Asteras Tripolis':                 'Asteras Tripoli',
    'Skoda Xanthi':                     'Xanthi FC',
    'Xanthi':                           'Xanthi FC',
    'OFI':                              'OFI Crete',
    'Iraklis':                          'Iraklis Thessaloniki',
    'Levadiakos':                       'Levadiakos',
    'Kerkyra':                          'PAE Kerkyra',
    'Veria':                            'PAE Veria',
    'Larissa':                          'AEL Larissa',
    'AEL Larissa':                      'AEL Larissa',
    'Volos':                            'Volos NFC',
    'Apollon Smyrnis':                  'Apollon Smyrnis',

    # Turkey
    'Fenerbahçe':                       'Fenerbahce',
    'Galatasaray':                      'Galatasaray SK',
    'Beşiktaş':                         'Besiktas',
    'Trabzonspor':                      'Trabzonspor',
    'Konyaspor':                        'Konyaspor',
    'İstanbul Başakşehir':              'Istanbul Başakşehir',
    'Bursaspor':                        'Bursaspor',
    'Gaziantepspor':                    'Gaziantepspor',
    'Sivasspor':                        'Sivasspor',
    'Akhisarspor':                      'Akhisarspor',
    'Eskişehirspor':                    'Eskişehirspor',
    'Gençlerbirliği':                   'Gençlerbirliği',
    'Kayserispor':                      'Kayserispor',
    'Antalyaspor':                      'Antalyaspor',
    'Alanyaspor':                       'Alanyaspor',

    # Russia / Ukraine / Eastern Europe
    'CSKA Moscow':                      'PFC CSKA Moskva',
    'Spartak Moscow':                   'FC Spartak Moscow',
    'Lokomotiv Moscow':                 'FC Lokomotiv Moscow',
    'Dynamo Moscow':                    'FC Dynamo Moscow',
    'Zenit Saint Petersburg':           'FC Zenit Saint Petersburg',
    'Rubin Kazan':                      'FC Rubin Kazan',
    'Krasnodar':                        'FC Krasnodar',
    'Anzhi Makhachkala':                'FC Anzhi Makhachkala',
    'Rostov':                           'FC Rostov',
    'Terek Grozny':                     'FC Akhmat Grozny',
    'Akhmat Grozny':                    'FC Akhmat Grozny',
    'FC Moscow':                        'FC Moscow',
    'Amkar Perm':                       'Amkar Perm',
    'Tom Tomsk':                        'FC Tom Tomsk',
    'Saturn':                           'FC Saturn Ramenskoye',
    'Kuban Krasnodar':                  'Kuban Krasnodar',
    'Spartak Nalchik':                  'Spartak Nalchik',
    'Krylia Sovetov':                   'Krylia Sovetov Samara',
    'Krylia Sovetov Samara':            'Krylia Sovetov Samara',
    'Dynamo Kyiv':                      'FC Dynamo Kyiv',
    'Shakhtar Donetsk':                 'FK Shakhtar Donetsk',
    'Metalist Kharkiv':                 'Metalist Kharkiv',
    'Dnipro Dnipropetrovsk':            'FC Dnipro Dnipropetrovsk',
    'Dnipro':                           'FC Dnipro Dnipropetrovsk',
    'Chornomorets Odesa':               'Chornomorets Odessa',
    'Karpaty Lviv':                     'Karpaty Lviv',
    'Vorskla Poltava':                  'Vorskla Poltava',
    'Zorya Luhansk':                    'Zorya Lugansk',
    'Olimpik Donetsk':                  'Olimpik Donetsk',
    'Oleksandriya':                     'FC Oleksandriya',
    'Mariupol':                         'FC Mariupol',
    'Tavriya Simferopol':               'Tavriya Simferopol',
    'Metalurh Donetsk':                 'Metalurh Donetsk',
    'Metalurh Zaporizhzhia':            'Metalurh Zaporizhzhia',

    # Czech Republic / Slovakia
    'Sparta Prague':                    'AC Sparta Praha',
    'Slavia Prague':                    'SK Slavia Praha',
    'Viktoria Plzeň':                   'FC Viktoria Plzeň',
    'Plzeň':                            'FC Viktoria Plzeň',
    'Mladá Boleslav':                   'FK Mladá Boleslav',
    'Jablonec':                         'FK Jablonec',
    'Liberec':                          'FC Slovan Liberec',
    'Slovan Liberec':                   'FC Slovan Liberec',
    'Teplice':                          'FK Teplice',
    'Sigma Olomouc':                    'SK Sigma Olomouc',
    'Olomouc':                          'SK Sigma Olomouc',
    'Slovan Bratislava':                'ŠK Slovan Bratislava',
    'Trnava':                           'Spartak Trnava',
    'Spartak Trnava':                   'Spartak Trnava',
    'Žilina':                           'MŠK Žilina',
    'MŠK Žilina':                       'MŠK Žilina',
    'Ružomberok':                       'MFK Ružomberok',

    # Scandinavia
    'Copenhagen':                       'FC København',
    'Brøndby':                          'Brøndby IF',
    'Midtjylland':                      'FC Midtjylland',
    'Nordsjælland':                     'FC Nordsjælland',
    'Aalborg':                          'AaB',
    'AaB':                              'AaB',
    'Esbjerg':                          'Esbjerg fB',
    'OB':                               'Odense BK',
    'Lyngby':                           'Lyngby BK',
    'Randers':                          'Randers FC',
    'Sønderjyske':                      'SønderjyskE',
    'Silkeborg':                        'Silkeborg IF',
    'Horsens':                          'AC Horsens',
    'Rosenborg':                        'Rosenborg BK',
    'Molde':                            'Molde FK',
    'Brann':                            'SK Brann',
    'Vålerenga':                        'Vålerenga IF',
    'Lillestrøm':                       'Lillestrøm SK',
    'Stabæk':                           'Stabæk',
    'Tromsø':                           'Tromsø IL',
    'Viking':                           'Viking FK',
    'Bodø/Glimt':                       'FK Bodø/Glimt',
    'Strømsgodset':                     'Strømsgodset',
    'Odd':                              'Odds BK',
    'Odds BK':                          'Odds BK',
    'Aalesund':                         'Aalesunds FK',
    'Sarpsborg 08':                     'Sarpsborg 08 FF',
    'Häcken':                           'BK Häcken',
    'BK Häcken':                        'BK Häcken',
    'AIK':                              'AIK',
    'IFK Göteborg':                     'IFK Goteborg',
    'IFK Norrköping':                   'IFK Norrköping',
    'Malmö FF':                         'Malmo FF',
    'Djurgården':                       'Djurgardens IF',
    'Djurgårdens IF':                   'Djurgardens IF',
    'Hammarby':                         'Hammarby',
    'Helsingborg':                      'Helsingborgs IF',
    'Helsingborgs IF':                  'Helsingborgs IF',
    'Kalmar FF':                        'Kalmar FF',
    'Halmstads BK':                     'Halmstads BK',
    'Östers IF':                        'Östers IF',
    'Elfsborg':                         'IF Elfsborg',
    'IF Elfsborg':                      'IF Elfsborg',
    'GAIS':                             'GAIS',
    'Gefle':                            'Gefle IF',
    'AGF':                              'AGF',
    'HJK':                              'HJK Helsinki',
    'TPS':                              'TPS Turku',
    'Tampere United':                   'Tampere United',
    'Inter Turku':                      'Inter Turku',
    'KuPS':                             'KuPS Kuopio',
    'Honka':                            'FC Honka',
    'FC Lahti':                         'FC Lahti',
    'Haka':                             'Haka Valkeakoski',
    'MyPa':                             'MYPA',
    'MYPA':                             'MYPA',

    # Balkans
    'Red Star Belgrade':                'FK Crvena Zvezda',
    'Crvena zvezda':                    'FK Crvena Zvezda',
    'Partizan':                         'FK Partizan',
    'Vojvodina':                        'FK Vojvodina',
    'Čukarički':                        'FK Čukarički',
    'Spartak Subotica':                 'Spartak Subotica',
    'OFK Beograd':                      'OFK Beograd',
    'Sarajevo':                         'FK Sarajevo',
    'Željezničar':                      'Zeljeznicar Sarajevo',
    'Široki Brijeg':                    'NK Siroki Brijeg',
    'Zrinjski Mostar':                  'HSK Zrinjski Mostar',
    'Borac Banja Luka':                 'Borac Banja Luka',
    'Dinamo Zagreb':                    'GNK Dinamo Zagreb',
    'Hajduk Split':                     'Hajduk Split',
    'Rijeka':                           'HNK Rijeka',
    'Lokomotiva Zagreb':                'Lokomotiva Zagreb',
    'Slaven Belupo':                    'NK Slaven Belupo',
    'Osijek':                           'NK Osijek',
    'Maribor':                          'NK Maribor',
    'Olimpija Ljubljana':               'NK Olimpija Ljubljana',
    'Domžale':                          'NK Domžale',
    'Celje':                            'NK Celje',
    'Koper':                            'FC Koper',
    'Mura':                             'NŠ Mura',

    # Romania / Bulgaria / Hungary / Poland
    'Steaua București':                 'FCSB',
    'FCSB':                             'FCSB',
    'Dinamo București':                 'FC Dinamo București',
    'Rapid București':                  'FC Rapid București',
    'Astra Giurgiu':                    'Astra Giurgiu',
    'CFR Cluj':                         'CFR Cluj',
    'Vaslui':                           'FC Vaslui',
    'Universitatea Craiova':            'Universitatea Craiova',
    'Politehnica Timișoara':            'FC Politehnica Timisoara',
    'Levski Sofia':                     'Levski Sofia',
    'CSKA Sofia':                       'CSKA Sofia',
    'Slavia Sofia':                     'PFC Slavia Sofia',
    'Lokomotiv Plovdiv':                'PFC Lokomotiv Plovdiv',
    'Lokomotiv Sofia':                  'Lokomotiv Sofia',
    'Litex Lovech':                     'PFC Litex Lovech',
    'Ludogorets Razgrad':               'PFC Ludogorets Razgrad',
    'Ludogorets':                       'PFC Ludogorets Razgrad',
    'Botev Plovdiv':                    'Botev Plovdiv',
    'Cherno More':                      'Cherno More Varna',
    'Beroe Stara Zagora':               'Beroe Stara Zagora',
    'Slavia Sofia':                     'PFC Slavia Sofia',
    'Debrecen':                         'Debreceni VSC',
    'Debreceni VSC':                    'Debreceni VSC',
    'Ferencváros':                      'Ferencvaros',
    'Videoton':                         'Videoton FC',
    'Honvéd':                           'Budapest Honvéd',
    'Újpest':                           'Újpest FC',
    'Diósgyőr':                         'Diósgyőri VTK',
    'MTK Budapest':                     'MTK',
    'Wisła Kraków':                     'Wisla Krakow',
    'Lech Poznań':                      'Lech Poznan',
    'Legia Warsaw':                     'Legia Warsaw',
    'Polonia Warsaw':                   'Polonia Warszawa',
    'Polonia Warszawa':                 'Polonia Warszawa',
    'Śląsk Wrocław':                    'Śląsk Wrocław',
    'Lechia Gdańsk':                    'Lechia Gdańsk',
    'Pogoń Szczecin':                   'Pogoń Szczecin',
    'Cracovia':                         'KS Cracovia',
    'Ruch Chorzów':                     'Ruch Chorzów',
    'Górnik Zabrze':                    'Górnik Zabrze',
    'Zagłębie Lubin':                   'Zaglebie Lubin',
    'Bełchatów':                        'GKS Bełchatów',

    # Cyprus / Israel / Other
    'APOEL':                            'APOEL Nikosia',
    'Anorthosis':                       'Anorthosis Famagusta',
    'AEK Larnaca':                      'AEK Larnaca',
    'Apollon Limassol':                 'Apollon Limassol',
    'AEL Limassol':                     'AEL Limassol',
    'Omonia':                           'Omonia Nicosia',
    'Omonia Nicosia':                   'Omonia Nicosia',
    'Maccabi Tel Aviv':                 'Maccabi Tel Aviv',
    'Maccabi Haifa':                    'Maccabi Haifa',
    'Hapoel Tel Aviv':                  'Hapoel Tel Aviv',
    'Hapoel Be\'er Sheva':              'Hapoel Be\'er Sheva',
    'Bnei Sakhnin':                     'Bnei Sakhnin',
    'Beitar Jerusalem':                 'Beitar Jerusalem',
    'Hapoel Haifa':                     'Hapoel Haifa',

    # Various
    'Vaduz':                            'FC Vaduz',
    'F91 Dudelange':                    'F91 Dudelange',
    'Differdange 03':                   'FC Differdange 03',
    'Jeunesse Esch':                    'Jeunesse Esch',
    'Fola Esch':                        'CS Fola Esch',
    'Drita':                            'KF Drita',
    'Tirana':                           'KF Tirana',
    'Skënderbeu':                       'KF Skënderbeu',
    'Vllaznia':                         'FK Vllaznia',
    'Partizani':                        'FK Partizani Tirana',
    'Teuta':                            'KS Teuta',
    'Kukësi':                           'FK Kukësi',
    'Laçi':                             'KF Laçi',
    'Sileks':                           'FK Sileks',
    'Vardar':                           'Vardar Skopje',
    'Sloga Jugomagnat':                 'Sloga Jugomagnat Skopje',
    'Pelister':                         'FK Pelister',
    'Rabotnički':                       'Rabotnicki',
    'Shkëndija':                        'KF Shkëndija',
    'Renova':                           'Renova',
    'Alashkert':                        'FC Alashkert',
    'Ararat-Armenia':                   'FC Ararat-Armenia',
    'Noah':                             'FC Noah',
    'Pyunik':                           'Pyunik',
    'Mika':                             'FC Mika',
    'Banants':                          'FC Banants',
    'Ulisses':                          'Ulisses FC',
    'Shirak':                           'Shirak SC',
    'Astana':                           'FK Astana',
    'Kairat':                           'Kairat',
    'FK Kairat':                        'Kairat',
    'Aktobe':                           'Aktobe',
    'Tobol':                            'FC Tobol',
    'Ordabasy':                         'FC Ordabasy',
    'Atyrau':                           'FC Atyrau',
    'Irtysh':                           'Irtysh Pavlodar',
    'Shakhter Karagandy':               'FC Shakhter Karagandy',
    'Qarabağ':                          'Qarabağ FK',
    'Gabala':                           'FK Gabala',
    'Inter Baku':                       'Inter Baku PIK',
    'Khazar Lankaran':                  'Khazar Lankaran',
    'Olimpik Baku':                     'Olimpik Baku',
    'AZAL Baku':                        'AZAL Baku',
    'Baku':                             'Baku',
    'Neftchi Baku':                     'Neftchi PFC Baku',
    'Dinamo Tbilisi':                   'Dinamo Tbilisi',
    'Torpedo Kutaisi':                  'Torpedo Kutaisi',
    'Sioni Bolnisi':                    'Sioni Bolnisi',
    'WIT Georgia':                      'WIT Georgia',
    'Locomotive Tbilisi':               'Locomotive Tbilisi',
    'Ameri Tbilisi':                    'Ameri Tbilisi',
    'Saburtalo Tbilisi':                'Saburtalo Tbilisi',
    'BATE Borisov':                     'BATE Borisov',
    'Dinamo Minsk':                     'Dinamo Minsk',
    'Shakhtyor Soligorsk':              'Shakhtyor Soligorsk',
    'Gomel':                            'Gomel',
    'Belshina Bobruisk':                'Belshina Bobruisk',
    'Naftan Novopolotsk':               'Naftan Novopolotsk',
    'Slavia Mozyr':                     'FC Slavia Mozyr',
    'MTZ-RIPO Minsk':                   'MTZ-RIPO Minsk',
    'BFC Daugava':                      'BFC Daugava',
    'Skonto':                           'Skonto',
    'Ventspils':                        'Ventspils',
    'Liepājas Metalurgs':               'Liepajas Metalurgs',
    'Liepāja':                          'FK Liepāja',
    'RFS':                              'FK RFS',
    'Riga':                             'Riga FC',
    'FBK Kaunas':                       'FBK Kaunas',
    'Ekranas':                          'FK Ekranas',
    'Atlantas':                         'Atlantas',
    'Sūduva':                           'FK Sūduva',
    'Kauno Žalgiris':                   'Kauno Žalgiris',
    'Žalgiris':                         'FK Žalgiris',
    'Sheriff Tiraspol':                 'Sheriff Tiraspol',
    'Zimbru Chișinău':                  'Zimbru Chisinau',
    'Tiraspol':                         'FC Tiraspol',
    'Dacia Chișinău':                   'Dacia Chișinău',
    'Milsami':                          'Milsami Orhei',
    'Petrocub':                         'CS Petrocub',
    'Rapid Ghidighici':                 'Rapid Ghidighici',
    'Sant Julià':                       'UE Sant Julia',
    'Santa Coloma':                     'FC Santa Coloma',
    'UE Santa Coloma':                  'UE Santa Coloma',
    'Lusitanos':                        'FC Lusitanos',
    'Inter Club d\'Escaldes':           'Inter Club d\'Escaldes',
    'Engordany':                        'CE Engordany',
    'KÍ':                               'KI Klaksvik',
    'KI Klaksvik':                      'KI Klaksvik',
    'KÍ Klaksvík':                      'KI Klaksvik',
    'B36':                              'B36 Torshavn',
    'B68':                              'B68 Toftir',
    'EB/Streymur':                      'EB / Streymur',
    'NSÍ Runavík':                      'NSI',
    'NSÍ':                              'NSI',
    'HB':                               'HB Torshavn',
    'HB Torshavn':                      'HB Torshavn',
    'Víkingur':                         'Vikingur Reykjavik',
    'Víkingur Reykjavík':               'Vikingur Reykjavik',
    'KR':                               'KR Reykjavik',
    'Valur':                            'Valur Reykjavik',
    'FH':                               'FH',
    'IBV':                              'IB Vestmannaeyja',
    'ÍBV':                              'IB Vestmannaeyja',
    'Stjarnan':                         'Stjarnan',
    'Breiðablik':                       'Breiðablik',
    'IA':                               'IA Akranes',
    'IA Akranes':                       'IA Akranes',
    'Linfield':                         'Linfield',
    'Glentoran':                        'Glentoran',
    'Cliftonville':                     'Cliftonville',
    'Crusaders':                        'Crusaders',
    'Coleraine':                        'Coleraine',
    'Portadown':                        'Portadown',
    'Larne':                            'Larne',
    'Ballymena United':                 'Ballymena United',
    'Cork City':                        'Cork City',
    'Shamrock Rovers':                  'Shamrock Rovers',
    'Bohemians':                        'Bohemians',
    'Bohemian':                         'Bohemians',
    'Derry City':                       'Derry City',
    'St Patrick\'s Athletic':           'St Patrick\'s Athletic',
    'Drogheda United':                  'Drogheda United',
    'Shelbourne':                       'Shelbourne',
    'TNS':                              'The New Saints',
    'The New Saints':                   'The New Saints',
    'Bala Town':                        'Bala Town',
    'Connah\'s Quay Nomads':            'Connah\'s Quay Nomads',
    'Bangor City':                      'Bangor City',
    'Llanelli':                         'Llanelli',
    'Rhyl':                             'Rhyl',
    'Marsaxlokk':                       'Marsaxlokk',
    'Birkirkara':                       'Birkirkara',
    'Hibernians':                       'Hibernians',
    'Floriana':                         'Floriana',
    'Sliema Wanderers':                 'Sliema Wanderers',
    'Valletta':                         'Valletta',
    'Balzan':                           'Balzan',
    'Gżira United':                     'Gżira United',
    'Tre Fiori':                        'Tre Fiori',
    'Tre Penne':                        'SP Tre Penne',
    'La Fiorita':                       'La Fiorita',
    'Folgore':                          'SS Folgore/Falciano',
    'Murata':                           'Murata',
    'Domagnano':                        'SS Domagnano',
    'Pennarossa':                       'SP Pennarossa',
    'Cosmos':                           'SS Cosmos',
    # Big-5 clubs that the sources name differently across eras. Each pair
    # was showing up as two teams, each with half the club's history.
    'St Pauli':                         'FC St. Pauli',
    'Como':                             'Como 1907',
    'Como Calcio':                      'Como 1907',
    'Troyes':                           'ESTAC Troyes',
    'Venezia':                          'Venezia FC',
    'AC Venezia':                       'Venezia FC',
    'CD Alaves':                        'Deportivo Alavés',
    'Alavés':                           'Deportivo Alavés',
    'Oviedo':                           'Real Oviedo',
    'Salernitana Sport':                'US Salernitana 1919',
    'Cremonese':                        'US Cremonese',
    'US Valenciennes-Anzin':            'Valenciennes FC',
    'Bielefeld':                        'Arminia Bielefeld',
    'AS Livorno':                       'AS Livorno Calcio',
    'Le Mans':                          'Le Mans FC',
    'Le Mans UC 72':                    'Le Mans FC',
    'Pescara':                          'Delfino Pescara',
    'Pescara Calcio':                   'Delfino Pescara',
    # football-data.co.uk short names for Ligue 1 1994-95 (engsoccerdata gap)
    'Cannes':                           'AS Cannes',
    'Martigues':                        'FC Martigues',
}

# One club under two or more names (by era or by source), found 2026-10-26
# by resolving every name in the games file to its Wikipedia article and
# checking each pair that never met and never shared a league season.
# Reserve sides ("(A)", "II") stay separate, and so do clubs that share a
# town but not a history (AFC Wimbledon / Wimbledon FC, Real Burgos / Burgos
# CF, GFC Ajaccio / AC Ajaccio). Logroñés, Extremadura and Mérida name two
# clubs each in different eras of the Copa del Rey rows, so they're left
# as they are. Old name -> the club's name.
SPLIT_CLUB_MERGES = {
    '1. FC Heidenheim': '1. FC Heidenheim 1846',
    'FSV Altmark Stendal': '1. FC Lok Stendal',
    'Lokomotive Altmark Stendal': '1. FC Lok Stendal',
    'Lokomotive/Altmark Stendal': '1. FC Lok Stendal',
    'FC Schweinfurt 05': '1. FC Schweinfurt 05',
    'Schweinfurt 05': '1. FC Schweinfurt 05',
    'FSV Mainz 05': '1. FSV Mainz 05',
    'Cesena FC': 'AC Cesena',
    'AC Chievo Verona': 'AC ChievoVerona',
    'Monza Brianza': 'AC Monza',
    'AC Perugia Calcio': 'AC Perugia',
    'Perugia': 'AC Perugia',
    'AC Reggiana 1919': 'AC Reggiana',
    'Reggiana': 'AC Reggiana',
    'Sparta Praha': 'AC Sparta Praha',
    'Bari': 'AS Bari',
    'SSC Bari': 'AS Bari',
    'FC Bergedorf 85': 'ASV Bergedorf 85',
    'Olimpik Baku': 'AZAL Baku',
    'Albacete': 'Albacete Balompié',
    'AltoVicentino': 'Altovicentino',
    'Ancona': 'Ancona Calcio',
    'Arandina': 'Arandina CF',
    'Artmedia Bratislava': 'Artmedia Petržalka',
    'Petrzalka Akademia': 'Artmedia Petržalka',
    'Ascoli': 'Ascoli Calcio',
    'Atlético Sanluqueño': 'Atlético Sanluqueño CF',
    'BSG Stahl Brandenburg': 'BSV Brandenburg',
    'Sibilla Flegrea': 'Bacoli Sibilla',
    'Banik Ostrava': 'Baník Ostrava',
    'Barry Town': 'Barry Town United',
    'Benevento': 'Benevento Calcio',
    'Brondby IF': 'Brøndby IF',
    'Kispesti Honved': 'Budapest Honvéd',
    'Burgos': 'Burgos CF',
    'Atlético Antoniano': 'CA Antoniano',
    'Atlético Cirbonero': 'CA Cirbonero',
    'Alcoyano': 'CD Alcoyano',
    'Leganés': 'CD Leganés',
    'Marino de Los Cristianos': 'CD Marino',
    'Mensajero': 'CD Mensajero',
    'Numancia': 'CD Numancia',
    'Tenerife': 'CD Tenerife',
    'Tudelano': 'CD Tudelano',
    'Villanovense': 'CF Villanovense',
    'Cacereño': 'CP Cacereño',
    'Petrocub Hîncești': 'CS Petrocub',
    'Padova': 'Calcio Padova',
    'Cardiff City': 'Cardiff City FC',
    'Carpi': 'Carpi FC',
    'Carrarese': 'Carrarese Calcio',
    'Atlético de Madrid': 'Club Atlético de Madrid',
    'Coruxo': 'Coruxo FC',
    'Cádiz': 'Cádiz CF',
    'Cordoba': 'Córdoba CF',
    'Córdoba': 'Córdoba CF',
    'Dagenham and Redbridge': 'Dagenham & Redbridge',
    'Delta Porto Tolle': 'Delta Rovigo',
    'Deportivo': 'Deportivo de La Coruña',
    'Gravesend & Northfleet': 'Ebbsfleet United',
    '1. SC Norderstedt': 'Eintracht Norderstedt',
    'FC Homburg': 'FC 08 Homburg',
    'FC Basel 1893': 'FC Basel',
    'Crotone': 'FC Crotone',
    'Flora Tallinn': 'FC Flora',
    'FC Ingolstadt': 'FC Ingolstadt 04',
    'Ingolstadt': 'FC Ingolstadt 04',
    'Illichivets Mariupol': 'FC Mariupol',
    'Messina': 'FC Messina',
    'FK Rostov': 'FC Rostov',
    'FC Schönberg': 'FC Schönberg 95',
    'Schönberg 95': 'FC Schönberg 95',
    'Sheriff Tiraspol': 'FC Sheriff',
    'Singen 04': 'FC Singen 04',
    'FC Viktoria Berlin': 'FC Viktoria 1889 Berlin',
    'FC Zurich': 'FC Zürich',
    'Astoria Walldorf': 'FC-Astoria Walldorf',
    'FC Astoria Walldorf': 'FC-Astoria Walldorf',
    'Levadia Tallinn': 'FCI Levadia',
    'FC Steaua Bucureşti': 'FCSB',
    'FC Krasnodar': 'FK Krasnodar',
    'Modriča Maxima': 'FK Modrica',
    'FK Zalgiris Vilnius': 'FK Žalgiris',
    'Zalgiris Vilnius': 'FK Žalgiris',
    'Optik Rathenow': 'FSV Optik Rathenow',
    'Farnborough Town': 'Farnborough FC',
    'Fenerbahce': 'Fenerbahçe SK',
    'FeralpiSalò': 'Feralpisalò',
    'Andria BAT': 'Fidelis Andria',
    'Admira Wacker Mödling': 'Flyeralarm Admira',
    'Gimnàstic': 'Gimnàstic de Tarragona',
    'Gimnástica': 'Gimnástica Torrelavega',
    'Gimnástica de Torrelavega': 'Gimnástica Torrelavega',
    'Hampton & Richmond': 'Hampton & Richmond Borough',
    'Hayes & Yeading': 'Hayes & Yeading United',
    'Huddersfield': 'Huddersfield Town AFC',
    'Huddersfield Town': 'Huddersfield Town AFC',
    'Hércules': 'Hércules CF',
    'Saburtalo Tbilisi': 'Iberia 1999',
    'SSV Jahn Regensburg': 'Jahn Regensburg',
    'SS Juve Stabia': 'Juve Stabia',
    'Bayer Uerdingen': 'KFC Uerdingen 05',
    'KFC Uerdingen': 'KFC Uerdingen 05',
    'Inter Baku PIK': 'Keşla',
    'Kingstonian': 'Kingstonian FC',
    'Kosice': 'Košice',
    'LASK': 'LASK Linz',
    'Châteauroux': 'LB Châteauroux',
    'LB Chateauroux': 'LB Châteauroux',
    'FC Hansa Lüneburg': 'LSK Hansa',
    'Legia Warszawa': 'Legia Warsaw',
    'La Hoya Lorca': 'Lorca FC',
    'Luton Town': 'Luton Town FC',
    'MFK Ruzomberok': 'MFK Ružomberok',
    'Videoton FC': 'MOL Fehérvár',
    'Olimpi Rustavi': 'Metalurgi Rustavi',
    'Modena': 'Modena FC',
    'MSK Zilina': 'MŠK Žilina',
    'Publikum': 'NK Celje',
    'NK Domzale': 'NK Domžale',
    'Post Neubrandenburg': 'Neubrandenburg 04',
    'Nuneaton Borough AFC': 'Nuneaton Town',
    'Náxara': 'Náxara CD',
    'Odd Grenland': 'Odds BK',
    'Olímpic Xàtiva': 'Olímpic',
    'Olímpic de Xátiva': 'Olímpic',
    'Oțelul Galați': 'Oţelul Galaţi',
    'Peña Sport': 'Peña Sport FC',
    'Piacenza': 'Piacenza Calcio',
    'AC Pisa': 'Pisa SC',
    'Pisa': 'Pisa SC',
    'Port Vale': 'Port Vale FC',
    'Pyunik': 'Pyunik FC',
    'Balompédica Linense': 'RB Linense',
    'Celta de Vigo': 'RC Celta de Vigo',
    'RCD Espanyol': 'RCD Espanyol de Barcelona',
    'Murcia': 'Real Murcia',
    'Real Murcia CF': 'Real Murcia',
    'Real Ávila': 'Real Ávila CF',
    'Recreativo': 'Recreativo de Huelva',
    'Recreativo Huelva': 'Recreativo de Huelva',
    'Reggina': 'Reggina Calcio',
    'Reggina 1914': 'Reggina Calcio',
    'LR Ahlen': 'Rot Weiss Ahlen',
    'Rot-Weiß Ahlen': 'Rot Weiss Ahlen',
    'Rot Weiss Essen': 'Rot-Weiss Essen',
    'FC Rot-Weiß Erfurt': 'Rot-Weiß Erfurt',
    'Rot-Weiss Erfurt': 'Rot-Weiß Erfurt',
    'Rot-Weiss Oberhausen': 'Rot-Weiß Oberhausen',
    'FK Rudar Pljevlja': 'Rudar Pljevlja',
    'SC Paderborn': 'SC Paderborn 07',
    'TuS Paderborn-Neuhaus': 'SC Paderborn 07',
    'SC Wiedenbrück 2000': 'SC Wiedenbrück',
    'Compostela': 'SD Compostela',
    'Huesca': 'SD Huesca',
    'Ponferradina': 'SD Ponferradina',
    'SG Wattenscheid': 'SG Wattenscheid 09',
    'Wattenscheid 09': 'SG Wattenscheid 09',
    'S.P.A.L.': 'SPAL',
    'SPAL 2013 Ferrara': 'SPAL',
    'Elversberg': 'SV 07 Elversberg',
    'SV Elversberg': 'SV 07 Elversberg',
    'SV Straelen': 'SV 19 Straelen',
    'SV Mettlach': 'SV 1920 Mettlach',
    'SV Babelsberg': 'SV Babelsberg 03',
    'Darmstadt 98': 'SV Darmstadt 98',
    'SV Wehen': 'SV Wehen Wiesbaden',
    'Wehen Wiesbaden': 'SV Wehen Wiesbaden',
    'SV Niederauerbach': 'SVN Zweibrücken',
    'FC Sachsen Leipzig': 'Sachsen Leipzig',
    'Unione Sanremo': 'Sanremese',
    'BSV Schwarz-Weiß Rehden': 'Schwarz-Weiß Rehden',
    'Servette Geneve': 'Servette FC',
    'Greuther Furth': 'SpVgg Greuther Fürth',
    'Greuther Fürth': 'SpVgg Greuther Fürth',
    'SpVgg Fürth': 'SpVgg Greuther Fürth',
    'Spezia': 'Spezia Calcio',
    'Sporting Gijón': 'Sporting de Gijón',
    'St Albans City': 'St. Albans City',
    'Stabaek': 'Stabæk',
    'Standard Liege': 'Standard Liège',
    'Stevenage Borough': 'Stevenage FC',
    'Swansea City': 'Swansea City AFC',
    '1860 Munich': 'TSV 1860 München',
    '1860 München': 'TSV 1860 München',
    'Ternana': 'Ternana Calcio',
    'Total Network Solutions': 'The New Saints',
    'Mladost Podgorica': 'Titograd Podgorica',
    'Torpedo Zhodino': 'Torpedo-BelAZ Zhodino',
    'Treviso': 'Treviso FBC',
    'Conquense': 'UB Conquense',
    'AlbinoLeffe': 'UC AlbinoLeffe',
    'Almería': 'UD Almería',
    'Mutilvera': 'UD Mutilvera',
    'Poblense': 'UD Poblense',
    'Salamanca': 'UD Salamanca',
    'Lleida': 'UE Lleida',
    'Palermo FC': 'US Città di Palermo',
    'Foggia': 'US Foggia',
    'Foggia Calcio': 'US Foggia',
    'Triestina': 'US Triestina',
    'Unionistas': 'Unionistas CF',
    '1. FC Lok Leipzig': 'VfB Leipzig',
    'L.R. Vicenza': 'Vicenza Calcio',
    'L.R. Vicenza Virtus': 'Vicenza Calcio',
    'Vicenza': 'Vicenza Calcio',
    'FC Viktoria Köln': 'Viktoria Köln',
    'Vitória SC': 'Vitória Guimarães',
    'Valerenga IF': 'Vålerenga IF',
    'SV Waldhof Mannheim': 'Waldhof Mannheim',
    'Weston-Super-Mare': 'Weston-super-Mare',
    'Worksop Town': 'Worksop Town FC',
    'Wuppertaler SV Borussia': 'Wuppertaler SV',
    'Xerez': 'Xerez CD',
    'Yeclano': 'Yeclano Deportivo',
    'Olimpia Bălți': 'Zaria Bălți',
    'IA Akranes': 'ÍA',
    'Ujpesti Dozsa SC': 'Újpest FC',
    'SK Slovan Bratislava': 'ŠK Slovan Bratislava',
}


def clean_team_name(name):
    """Source artifacts: non-breaking spaces, a forfeit's "[awarded]" tag."""
    name = re.sub(r'\s*\[awarded\]\s*$', '', name.replace('\xa0', ' '))
    return re.sub(r'\s+', ' ', name).strip()


def canonical_team(name):
    """A stored or normalized name -> the club's one name."""
    name = clean_team_name(name)
    name = TEAM_NAME_MAP.get(name, name)
    return SPLIT_CLUB_MERGES.get(name, name)


def normalize_team(raw_name):
    # Strip country code: "Arsenal FC (ENG)" → "Arsenal FC"
    name = re.sub(r'\s*\([A-Z]{2,3}\)\s*$', '', clean_team_name(raw_name)).strip()
    return canonical_team(name)


def fix_awarded_rows(frame):
    """Forfeits that parsed with both clubs in home_team ("Villarreal CF
    (ESP) v Qarabağ FK") and "[awarded]" as away_team: split them back out."""
    bad = frame['away_team'].astype(str).str.strip().eq('[awarded]') & frame['home_team'].astype(str).str.contains(' v ')
    for i in frame.index[bad]:
        h, a = frame.at[i, 'home_team'].split(' v ', 1)
        frame.at[i, 'home_team'] = normalize_team(h)
        frame.at[i, 'away_team'] = normalize_team(a)
    return frame

# ============================================================
# STEP 1 - LOAD DOMESTIC LEAGUE JSON
# ============================================================
# Schema: { "name": "...", "matches": [ { "round", "date", "time",
#           "team1", "team2", "score": { "ht": [h,a], "ft": [h,a] } } ] }

# League kickoffs (UTC) seen this run, {(date, home, away): ISO}, saved to
# league_kickoffs.csv for Daily Matchups: football-data.co.uk's Time column
# (UK time, published from 2019-20) and football-data.org's utcDate.
LEAGUE_KICKOFFS = {}


def _uk_kickoff(date_str, time_str):
    t = str(time_str).strip()
    if not re.match(r'^\d{1,2}:\d{2}$', t):
        return None
    local = pd.Timestamp(f"{date_str} {t}").tz_localize('Europe/London', ambiguous='NaT', nonexistent='NaT')
    return None if pd.isna(local) else local.tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ')


def load_domestic_fdco(season, leagues=None):
    # football-data.co.uk season code: "2011-12" → "1112"
    season_code = f"{season[2:4]}{season[5:7]}"
    rows = []
    for league, code in FDCO_LEAGUE_CODES.items():
        if leagues is not None and league not in leagues:
            continue
        url = f'{FDCO_BASE}/{season_code}/{code}.csv'
        try:
            # allow_redirects=False: football-data.co.uk 301s a not-yet-published
            # season file to an unrelated league's CSV (observed: 2026-27 SP1.csv,
            # before La Liga's real season file existed, redirected to SC1.csv -
            # Scottish Championship - silently ingesting mislabeled "La Liga" games).
            # A real published file always returns 200 directly, never a redirect.
            r = requests.get(url, timeout=10, allow_redirects=False)
            if r.status_code != 200:
                print(f"  Warning: {league} {season} not available ({r.status_code})")
                continue
            df_csv = pd.read_csv(
                io.StringIO(r.text),
                usecols=lambda c: c in ['Date', 'Time', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'],
                dtype={'FTHG': 'Int64', 'FTAG': 'Int64'},
            )
            df_csv = df_csv.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
            for _, m in df_csv.iterrows():
                try:
                    parsed_date = pd.to_datetime(m['Date'], dayfirst=True)
                except Exception:
                    continue
                if 'Time' in m.index:
                    ko = _uk_kickoff(parsed_date.strftime('%Y-%m-%d'), m['Time'])
                    if ko:
                        LEAGUE_KICKOFFS[(parsed_date.strftime('%Y-%m-%d'),
                                         normalize_team(str(m['HomeTeam']).strip()),
                                         normalize_team(str(m['AwayTeam']).strip()))] = ko
                rows.append({
                    'date':            parsed_date.strftime('%Y-%m-%d'),
                    'home_team':       normalize_team(str(m['HomeTeam']).strip()),
                    'away_team':       normalize_team(str(m['AwayTeam']).strip()),
                    'home_score':      int(m['FTHG']),
                    'away_score':      int(m['FTAG']),
                    'competition':     league,
                    'neutral':         False,
                    'shootout_winner': None,
                })
        except Exception as e:
            print(f"  Warning: could not load {league} {season}: {e}")
    return rows

# ============================================================
# STEP 1b - LOAD HISTORICAL DOMESTIC + CL FROM ENGSOCCERDATA
# ============================================================
# jalapic/engsoccerdata provides clean CSVs for the 5 domestic leagues
# (1888-2024 for England, similar coverage for others) and Champions League /
# European Cup (1955-2017). We use it for the 1992-93 -> 2010-11 backfill
# window only - the existing fdco + openfootball pipeline takes over from
# 2011-12 onward.
#
# Season convention: row Season=N denotes the N -> N+1 campaign.
# Bundesliga file mixes tier 1 + tier 2; we filter to tier=1 only.
# The "FT" column has form "H-A" (e.g., "2-1"); hgoal/vgoal already split.

# Module-level cache so each CSV downloads once across all seasons.
_engsoccerdata_cache = {}

def _load_engsoccerdata_csv(filename):
    if filename in _engsoccerdata_cache:
        return _engsoccerdata_cache[filename]
    url = f'{ENGSOCCERDATA_BASE}/{filename}'
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        df_csv = pd.read_csv(io.StringIO(r.text), low_memory=False)
        _engsoccerdata_cache[filename] = df_csv
        return df_csv
    except Exception as e:
        print(f"  Warning: could not load engsoccerdata {filename}: {e}")
        _engsoccerdata_cache[filename] = pd.DataFrame()
        return _engsoccerdata_cache[filename]


def load_domestic_engsoccerdata(season):
    """Load all 5 domestic leagues for the given season string (e.g., '1992-93')
    from engsoccerdata CSVs. Returns dict-list matching load_domestic_fdco schema."""
    season_year = int(season[:4])
    rows = []
    for league, filename in ENGSOCCERDATA_FILES.items():
        df_csv = _load_engsoccerdata_csv(filename)
        if df_csv.empty:
            continue
        sdf = df_csv[df_csv['Season'] == season_year].copy()
        if 'tier' in sdf.columns:
            sdf = sdf[sdf['tier'] == 1]
        if sdf.empty:
            print(f"  Warning: engsoccerdata {league} {season} has no rows")
            continue
        sdf = sdf.dropna(subset=['Date', 'home', 'visitor', 'hgoal', 'vgoal'])
        for _, m in sdf.iterrows():
            try:
                parsed_date = pd.to_datetime(m['Date'])
            except Exception:
                continue
            rows.append({
                'date':            parsed_date.strftime('%Y-%m-%d'),
                'home_team':       normalize_team(str(m['home']).strip()),
                'away_team':       normalize_team(str(m['visitor']).strip()),
                'home_score':      int(m['hgoal']),
                'away_score':      int(m['vgoal']),
                'competition':     league,
                'neutral':         False,
                'shootout_winner': None,
            })
    return rows


def load_champs_engsoccerdata(season):
    """Load Champions League / European Cup for the given season from
    engsoccerdata's champs.csv. Sets comp_season so the CL champion logic
    in step 10c works the same way as the openfootball-derived rows."""
    season_year = int(season[:4])
    df_csv = _load_engsoccerdata_csv('champs.csv')
    if df_csv.empty:
        return []
    sdf = df_csv[df_csv['Season'] == season_year].copy()
    if sdf.empty:
        return []
    sdf = sdf.dropna(subset=['Date', 'home', 'visitor', 'hgoal', 'vgoal'])
    rows = []
    for _, m in sdf.iterrows():
        try:
            parsed_date = pd.to_datetime(m['Date'])
        except Exception:
            continue
        # pens column: e.g. "5-4" if a shootout was played, NaN otherwise.
        # When present, the AET score is in hgoal/vgoal and we encode the
        # shootout winner so step 5 can override the margin to ±0.5.
        shootout_winner = None
        pens_val = m.get('pens')
        if pd.notna(pens_val) and isinstance(pens_val, str) and '-' in pens_val:
            try:
                ph, pa = (int(x) for x in pens_val.split('-'))
                home_norm = normalize_team(str(m['home']).strip())
                away_norm = normalize_team(str(m['visitor']).strip())
                shootout_winner = home_norm if ph > pa else away_norm
            except Exception:
                shootout_winner = None
        rows.append({
            'date':            parsed_date.strftime('%Y-%m-%d'),
            'home_team':       normalize_team(str(m['home']).strip()),
            'away_team':       normalize_team(str(m['visitor']).strip()),
            'home_score':      int(m['hgoal']),
            'away_score':      int(m['vgoal']),
            'competition':     'Champions League',
            'comp_season':     season,
            'neutral':         False,
            'shootout_winner': shootout_winner,
        })
    return rows


def load_facup_engsoccerdata(season):
    """Load FA Cup matches for the given season from engsoccerdata facup.csv.
    Coverage: 1871-2018 (138 seasons). Used for FA Cup history up to 2017-18;
    openfootball/england facup.txt takes over from 2018-19 onward.
    Schema: Date, Season, home, visitor, FT, hgoal, vgoal, round, tie, aet, pen, pens, hp, vp, ..."""
    season_year = int(season[:4])
    df_csv = _load_engsoccerdata_csv('facup.csv')
    if df_csv.empty:
        return []
    sdf = df_csv[df_csv['Season'] == season_year].copy()
    if sdf.empty:
        return []
    sdf = sdf.dropna(subset=['Date', 'home', 'visitor', 'hgoal', 'vgoal'])
    rows = []
    for _, m in sdf.iterrows():
        try:
            parsed_date = pd.to_datetime(m['Date'])
        except Exception:
            continue
        # facup.csv stores penalty shootout info in 'pens' column as "h-a" string
        # (e.g., "5-4") with hp/vp as integer counts. Use pens when hgoal == vgoal.
        shootout_winner = None
        if int(m['hgoal']) == int(m['vgoal']):
            pens_val = m.get('pens')
            if pd.notna(pens_val) and isinstance(pens_val, str) and '-' in pens_val:
                try:
                    ph, pa = (int(x) for x in pens_val.split('-'))
                    home_norm = normalize_team(str(m['home']).strip())
                    away_norm = normalize_team(str(m['visitor']).strip())
                    shootout_winner = home_norm if ph > pa else away_norm
                except Exception:
                    pass
        rows.append({
            'date':            parsed_date.strftime('%Y-%m-%d'),
            'home_team':       normalize_team(str(m['home']).strip()),
            'away_team':       normalize_team(str(m['visitor']).strip()),
            'home_score':      int(m['hgoal']),
            'away_score':      int(m['vgoal']),
            'competition':     'FA Cup',
            'comp_season':     season,
            'neutral':         False,
            'shootout_winner': shootout_winner,
        })
    return rows


# ============================================================
# STEP 1d - LOAD HISTORICAL DOMESTIC CUPS
# ============================================================
# Phase 3b backfill: scrape_domestic_cups.py produces a static CSV of
# DFB-Pokal / Copa del Rey / Coppa Italia matches for the historical era
# before openfootball took over. Coverage is uneven by year - older
# Wikipedia pages use a non-fevent format we can't fully parse, but the
# finals are always captured (which is what champion / treble detection
# needs). Where we have full rounds, those add rating signal too.

_cups_historical_df = None

def _load_cups_historical():
    global _cups_historical_df
    if _cups_historical_df is not None:
        return _cups_historical_df
    try:
        _cups_historical_df = pd.read_csv('cups_historical.csv')
    except FileNotFoundError:
        print("  Warning: cups_historical.csv not found - skipping cup backfill")
        _cups_historical_df = pd.DataFrame()
    return _cups_historical_df


def load_cup_historical(season, cup):
    df_csv = _load_cups_historical()
    if df_csv.empty:
        return []
    sdf = df_csv[(df_csv['comp_season'] == season) & (df_csv['cup'] == cup)].copy()
    if sdf.empty:
        return []
    sdf = sdf.dropna(subset=['date', 'home', 'visitor', 'hgoal', 'vgoal'])
    rows = []
    for _, m in sdf.iterrows():
        try:
            parsed_date = pd.to_datetime(m['date'])
        except Exception:
            continue
        sw_raw = m.get('shootout_winner')
        if pd.notna(sw_raw) and isinstance(sw_raw, str) and sw_raw.strip():
            shootout_winner = normalize_team(sw_raw.strip())
        else:
            shootout_winner = None
        rows.append({
            'date':            parsed_date.strftime('%Y-%m-%d'),
            'home_team':       normalize_team(str(m['home']).strip()),
            'away_team':       normalize_team(str(m['visitor']).strip()),
            'home_score':      int(m['hgoal']),
            'away_score':      int(m['vgoal']),
            'competition':     cup,
            'comp_season':     season,
            'neutral':         False,
            'shootout_winner': shootout_winner,
        })
    return rows


# ============================================================
# STEP 1c - LOAD HISTORICAL UEFA CUP / EUROPA LEAGUE
# ============================================================
# Phase 2 backfill: scrape_el_uefacup.py produces a static CSV of UEFA Cup
# and Europa League matches from 2004-05 through 2019-20 (sourced from
# Wikipedia season sub-pages). The 2020-21+ era is already covered by
# openfootball/champions-league el.txt files via parse_european_txt.
#
# The CSV schema mirrors champs.csv: date, home, visitor, FT, hgoal, vgoal,
# comp_season, shootout_winner. We label everything as 'Europa League' even
# for the pre-2009 UEFA Cup era - they're a single continuous competition
# lineage and the front-end only knows EL/CL/Conference League.

_uefacup_historical_df = None

def _load_uefacup_historical():
    global _uefacup_historical_df
    if _uefacup_historical_df is not None:
        return _uefacup_historical_df
    try:
        _uefacup_historical_df = pd.read_csv('uefacup_historical.csv')
    except FileNotFoundError:
        print("  Warning: uefacup_historical.csv not found - skipping UEFA Cup backfill")
        _uefacup_historical_df = pd.DataFrame()
    return _uefacup_historical_df


def load_uefacup_historical(season):
    """Return UEFA Cup / Europa League matches for the given season string
    (e.g., '2005-06') as dict-list matching the schema used elsewhere."""
    df_csv = _load_uefacup_historical()
    if df_csv.empty:
        return []
    sdf = df_csv[df_csv['comp_season'] == season].copy()
    if sdf.empty:
        return []
    sdf = sdf.dropna(subset=['date', 'home', 'visitor', 'hgoal', 'vgoal'])
    rows = []
    for _, m in sdf.iterrows():
        try:
            parsed_date = pd.to_datetime(m['date'])
        except Exception:
            continue
        sw_raw = m.get('shootout_winner')
        if pd.notna(sw_raw) and isinstance(sw_raw, str) and sw_raw.strip():
            shootout_winner = normalize_team(sw_raw.strip())
        else:
            shootout_winner = None
        rows.append({
            'date':            parsed_date.strftime('%Y-%m-%d'),
            'home_team':       normalize_team(str(m['home']).strip()),
            'away_team':       normalize_team(str(m['visitor']).strip()),
            'home_score':      int(m['hgoal']),
            'away_score':      int(m['vgoal']),
            'competition':     'Europa League',
            'comp_season':     season,
            'neutral':         False,
            'shootout_winner': shootout_winner,
        })
    return rows


# ============================================================
# STEP 2 - PARSE EUROPEAN COMPETITION TXT (CL + EL)
# ============================================================
# Used for both Champions League (cl.txt) and Europa League (el.txt).
# Both files live in openfootball/champions-league and share the same format.
#
#   Section headers  →  lines starting with =, #, »  (skip)
#   Date lines       →  "  Thu Sep/21 2023" or "  Thu Oct/5" (year implicit after first)
#   Match lines      →  "    21.00  Team A (XX)  v  Team B (XX)  2-1 (1-0)"
#   AET              →  "...  2-1 a.e.t. (1-1, 0-0)"        → use 2-1 as ft score
#   Penalties        →  "...  4-1 pen. 1-1 a.e.t."          → match score=1-1, winner by pen
#
# Two-legged knockout ties: each leg is a separate line, treated as
# an independent game. Aggregate score is irrelevant for fakeronjan WLS.

_MONTH_MAP = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,  'May': 5,  'Jun': 6,
    'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}

# Date line: optional day-of-week, then Mon/DD, optional year.
# Some openfootball country-cup files wrap the date in square brackets like
# "[Tue Sep/22]" - the regex tolerates either form.
_RE_DATE = re.compile(
    r'^\s*\[?\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Za-z]+)/(\d{1,2})(?:\s+(\d{4}))?\s*\]?'
)

# Penalty match: "pen_h-pen_a pen. match_h-match_a a.e.t."
_RE_PEN = re.compile(
    r'^\s+(?:\d{1,2}\.\d{2}\s+)?(.+?)\s+v\s+(.+?)\s+'
    r'(\d+)-(\d+)\s+pen\.\s+(\d+)-(\d+)\s+a\.e\.t\.'
)

# AET (no penalties): score includes extra time, no shootout needed
_RE_AET = re.compile(
    r'^\s+(?:\d{1,2}\.\d{2}\s+)?(.+?)\s+v\s+(.+?)\s+'
    r'(\d+)-(\d+)\s+a\.e\.t\.'
)

# Regular match (with or without halftime score in parentheses)
_RE_MATCH = re.compile(
    r'^\s+(?:\d{1,2}\.\d{2}\s+)?(.+?)\s+v\s+(.+?)\s+'
    r'(\d+)-(\d+)'
    r'(?:\s+\([\d\-,\s]+\))?'
    r'\s*$'
)

# Some openfootball country-cup files (notably Coppa Italia 2020-21 → 2023-24)
# use an older format that omits the " v " separator and writes the score
# inline between the home and away team:
#   "  20.30  Como 1907                3-4 pen. 2-2 a.e.t. (2-2, 1-0)  US Catanzaro"
#   "  18.30  Ternana Calcio           4-3 pen. 1-1 a.e.t. (1-1, 0-1)  US Avellino"
#   "  19.00  AC Perugia Calcio        1-0 (0-0)  FC Südtirol"
# The split between team A and the score (and between the trailing
# parenthetical and team B) is two-or-more spaces.
_RE_OLDCUP_PEN = re.compile(
    r'^\s+(?:\d{1,2}\.\d{2}\s+)?(.+?)\s{2,}'
    r'(\d+)-(\d+)\s+pen\.\s+(\d+)-(\d+)\s+a\.e\.t\.'
    r'(?:\s+\([\d\-,\s]+\))?'
    r'\s{2,}(.+?)\s*$'
)
_RE_OLDCUP_AET = re.compile(
    r'^\s+(?:\d{1,2}\.\d{2}\s+)?(.+?)\s{2,}'
    r'(\d+)-(\d+)\s+a\.e\.t\.'
    r'(?:\s+\([\d\-,\s]+\))?'
    r'\s{2,}(.+?)\s*$'
)
_RE_OLDCUP_MATCH = re.compile(
    r'^\s+(?:\d{1,2}\.\d{2}\s+)?(.+?)\s{2,}'
    r'(\d+)-(\d+)'
    r'(?:\s+\([\d\-,\s]+\))?'
    r'\s{2,}(.+?)\s*$'
)

# Wikipedia loader. Used for current-season Europa League and Conference League
# because openfootball dropped el.txt and conf.txt starting 2025-26 and FDA's
# free tier doesn't cover those competitions. Same row-dict shape as
# parse_european_txt - drop-in replacement.
WIKI_BASE = 'https://en.wikipedia.org'
WIKI_UA = 'zidane-data-collection/1.0 (https://github.com/fakeronjan/zidane; current-season UEFA backfill)'
_WIKI_SCORE_RE = re.compile(r'(\d+)\s*[–\-]\s*(\d+)')
_WIKI_PEN_RE = re.compile(r'Penalties.*?(\d+)\s*[–\-]\s*(\d+)', re.IGNORECASE | re.DOTALL)


def _wiki_team_text(th):
    """Pull the canonical team name from a .fhome or .faway TH cell, skipping
    the flag-icon's <a> (which links to the country FA, not the team)."""
    if not th:
        return None
    name_span = th.find(attrs={'itemprop': 'name'})
    scope = name_span if name_span else th
    for a in scope.find_all('a'):
        if a.find_parent(class_='flagicon'):
            continue
        return a.get_text(strip=True)
    return scope.get_text(' ', strip=True)


def _wiki_parse_footballbox(box, competition, season):
    """Extract one match row from a <div class='footballbox'>. Returns dict or None
    if the match is unplayed or unparseable."""
    date_node = box.find(class_=lambda c: c and 'dtstart' in c.split())
    if not date_node:
        return None
    date_str = date_node.get_text(strip=True)  # YYYY-MM-DD
    score_node = box.find(class_='fscore')
    if not score_node:
        return None
    sm = _WIKI_SCORE_RE.search(score_node.get_text(' ', strip=True))
    if not sm:
        return None
    home_goals, away_goals = int(sm.group(1)), int(sm.group(2))
    home_raw = _wiki_team_text(box.find(class_='fhome'))
    away_raw = _wiki_team_text(box.find(class_='faway'))
    if not home_raw or not away_raw:
        return None
    home = normalize_team(home_raw)
    away = normalize_team(away_raw)
    shootout_winner = None
    if home_goals == away_goals:
        pen = _WIKI_PEN_RE.search(box.get_text(' ', strip=True))
        if pen:
            ph, pa = int(pen.group(1)), int(pen.group(2))
            if ph != pa:
                shootout_winner = home if ph > pa else away
    return {
        'date':            date_str,
        'home_team':       home,
        'away_team':       away,
        'home_score':      home_goals,
        'away_score':      away_goals,
        'competition':     competition,
        'comp_season':     season,
        'neutral':         False,
        'shootout_winner': shootout_winner,
    }


def load_european_from_wikipedia(season, competition_label, wiki_token):
    """Scrape Wikipedia for current-season UEFA Europa or Conference League
    matches. Pulls league phase + knockout phase sub-pages. Returns rows in
    parse_european_txt shape, or None on failure so caller can fall back."""
    start_year = int(season[:4])
    end2 = str(start_year + 1)[-2:]
    # Wikipedia uses U+2013 EN DASH (%E2%80%93) in season slugs.
    season_slug = f'{start_year}%E2%80%93{end2}'
    headers = {'User-Agent': WIKI_UA}
    all_rows = []
    for sub in ('_league_phase', '_knockout_phase'):
        url = f'{WIKI_BASE}/wiki/{season_slug}_UEFA_{wiki_token}{sub}'
        try:
            r = requests.get(url, headers=headers, timeout=30)
        except Exception as e:
            print(f"  Warning: Wikipedia fetch failed for {competition_label}{sub}: {e}")
            return None
        if r.status_code != 200:
            print(f"  Warning: Wikipedia HTTP {r.status_code} for {competition_label}{sub}")
            return None
        soup = BeautifulSoup(r.text, 'html.parser')
        for box in soup.select('div.footballbox'):
            row = _wiki_parse_footballbox(box, competition_label, season)
            if row:
                all_rows.append(row)
    # Defensive dedupe - knockout legs are home/away separate so legitimate
    # rematches differ on (home, away) order.
    seen = set()
    out = []
    for r in all_rows:
        k = (r['date'], r['home_team'], r['away_team'])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


# football-data.org loader. Used for current-season Champions League because
# openfootball/champions-league is unreliable for the live season (days-to-weeks
# stale during the knockout rounds). Produces row dicts in the exact shape
# parse_european_txt returns so it's a drop-in replacement.
FDA_BASE = 'https://api.football-data.org/v4'

# Unplayed CL fixtures for the current season, written to cl_schedule.csv.
CL_SCHEDULE = []
# Unplayed Big-5 league fixtures for the current season, written to
# league_schedule.csv (Daily Matchups' next-day preview).
LEAGUE_SCHEDULE = []
FDA_LEAGUE_CODES = {'EPL': 'PL', 'La Liga': 'PD', 'Serie A': 'SA', 'Bundesliga': 'BL1', 'Ligue 1': 'FL1'}
# football-data.org's names for clubs whose league name differs.
FDA_LEAGUE_NAME_FIX = {
    'ES Troyes AC': 'ESTAC Troyes', 'RC Deportivo La Coruña': 'Deportivo de La Coruña',
    'Real Racing Club de Santander': 'Racing de Santander',
}


def load_league_schedule_fda(season):
    """Current-season Big-5 league fixtures from football-data.org: the
    unplayed ones (with kickoff) to LEAGUE_SCHEDULE, every kickoff to
    LEAGUE_KICKOFFS. Dates are the local (Paris) match day."""
    api_key = os.environ.get('FOOTBALL_DATA_KEY')
    if not api_key:
        return
    for league, code in FDA_LEAGUE_CODES.items():
        try:
            r = requests.get(f'{FDA_BASE}/competitions/{code}/matches', headers={'X-Auth-Token': api_key},
                             params={'season': int(season[:4])}, timeout=20)
        except Exception as e:
            print(f"  Warning: FDA fetch failed for {league} fixtures: {e}")
            continue
        if r.status_code != 200:
            print(f"  Warning: FDA HTTP {r.status_code} for {league} fixtures")
            continue
        for m in r.json().get('matches', []):
            h, a = (m.get('homeTeam') or {}).get('name'), (m.get('awayTeam') or {}).get('name')
            if not h or not a or not m.get('utcDate'):
                continue
            ts = pd.Timestamp(m['utcDate'])
            day = ts.tz_convert('Europe/Paris').strftime('%Y-%m-%d')
            ko = ts.tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ')
            h = FDA_LEAGUE_NAME_FIX.get(h) or normalize_team(h)
            a = FDA_LEAGUE_NAME_FIX.get(a) or normalize_team(a)
            LEAGUE_KICKOFFS[(day, h, a)] = ko
            if m.get('status') in ('SCHEDULED', 'TIMED'):
                LEAGUE_SCHEDULE.append({'date': day, 'kickoff': ko, 'home_team': h, 'away_team': a,
                                        'competition': league})
        time.sleep(6)       # free tier: 10 requests a minute


def load_european_from_fda(season, competition_label, fda_code):
    """Pull a full season of European competition matches from football-data.org.
    Returns None if the API key is missing or the request fails - caller should
    fall back to parse_european_txt in that case."""
    api_key = os.environ.get('FOOTBALL_DATA_KEY')
    if not api_key:
        return None

    start_year = int(season[:4])
    url = f'{FDA_BASE}/competitions/{fda_code}/matches'
    try:
        r = requests.get(url,
                         headers={'X-Auth-Token': api_key},
                         params={'season': start_year},
                         timeout=20)
    except Exception as e:
        print(f"  Warning: FDA fetch failed for {competition_label} {season}: {e}")
        return None
    if r.status_code != 200:
        print(f"  Warning: FDA HTTP {r.status_code} for {competition_label} {season}")
        return None

    rows = []
    for m in r.json().get('matches', []):
        if m.get('status') != 'FINISHED':
            # Fixtures still to play feed the CL odds sim (cl_odds.py).
            if fda_code == 'CL' and m.get('status') in ('SCHEDULED', 'TIMED', 'POSTPONED') \
                    and m.get('homeTeam', {}).get('name') and m.get('awayTeam', {}).get('name'):
                CL_SCHEDULE.append({'date': m['utcDate'][:10],
                                    'home_team': normalize_team(m['homeTeam']['name']),
                                    'away_team': normalize_team(m['awayTeam']['name']),
                                    'stage': m.get('stage', ''), 'comp_season': season,
                                    'kickoff': pd.Timestamp(m['utcDate']).tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ')})
            continue
        ft = (m.get('score') or {}).get('fullTime') or {}
        gh, ga = ft.get('home'), ft.get('away')
        if gh is None or ga is None:
            continue
        home = normalize_team(m['homeTeam']['name'])
        away = normalize_team(m['awayTeam']['name'])
        LEAGUE_KICKOFFS[(m['utcDate'][:10], home, away)] = \
            pd.Timestamp(m['utcDate']).tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ')   # CL kickoffs too
        duration = (m.get('score') or {}).get('duration', 'REGULAR')
        shootout_winner = None
        if duration == 'PENALTY_SHOOTOUT':
            pens = (m.get('score') or {}).get('penalties') or {}
            ph, pa = pens.get('home'), pens.get('away')
            if ph is not None and pa is not None:
                shootout_winner = home if ph > pa else away
                # FDA bug/quirk: in PSO matches, the `fullTime` score includes
                # the shootout kicks (e.g. 1-1 (4-3 pens) reports as 5-4 FT).
                # Subtract the pens to recover the post-ET, pre-shootout score.
                gh = int(gh) - ph
                ga = int(ga) - pa
        rows.append({
            'date':            m['utcDate'][:10],
            'home_team':       home,
            'away_team':       away,
            'home_score':      int(gh),
            'away_score':      int(ga),
            'competition':     competition_label,
            'comp_season':     season,
            'neutral':         m.get('stage') == 'FINAL',
            'shootout_winner': shootout_winner,
        })
    return rows


def parse_european_txt(season, competition, filename, repo_base=None):
    """Parse a football.TXT file from openfootball. By default reads from
    the champions-league repo; pass repo_base to read from a country repo
    (e.g., openfootball/deutschland for DFB-Pokal cup.txt files).

    Some country-cup files omit the year on the date line (older Coppa Italia
    format uses just "[Tue Sep/22]"). When that happens we seed current_year
    from the season string and flip it forward when we see a month wrap
    (Dec → Jan)."""
    base = repo_base if repo_base else CHAMPIONS_LEAGUE_BASE
    url = f'{base}/{season}/{filename}'
    rows = []
    try:
        text = requests.get(url, timeout=10).text
    except Exception as e:
        print(f"  Warning: could not load {competition} {season}: {e}")
        return rows

    current_date = None
    current_year = None
    last_month = None

    # Seed current_year from the season string so files that never list a
    # year (e.g., "[Tue Sep/22]") can still produce dates. The season starts
    # in autumn of the start year and ends in spring of the end year.
    try:
        current_year = int(season[:4])
    except Exception:
        pass

    for line in text.splitlines():
        # Skip headers and blank lines
        if not line.strip() or line.strip().startswith(('=', '#', '»')):
            continue

        # Date line
        dm = _RE_DATE.match(line)
        if dm:
            month_str, day_str, year_str = dm.group(1), dm.group(2), dm.group(3)
            month_num = _MONTH_MAP.get(month_str)
            if year_str:
                # Explicit year on the line - trust it, don't apply month-wrap.
                current_year = int(year_str)
            elif month_num and current_year and last_month is not None:
                # No explicit year. Detect month wrap (Dec -> Jan) and bump.
                if month_num < last_month and (last_month - month_num) >= 6:
                    current_year += 1
            if month_num and current_year:
                current_date = f"{current_year}-{month_num:02d}-{int(day_str):02d}"
                last_month = month_num
            continue

        if current_date is None:
            continue

        # Penalty match
        pm = _RE_PEN.match(line)
        if pm:
            team1, team2 = normalize_team(pm.group(1)), normalize_team(pm.group(2))
            pen_h, pen_a   = int(pm.group(3)), int(pm.group(4))
            match_h, match_a = int(pm.group(5)), int(pm.group(6))
            winner = team1 if pen_h > pen_a else team2
            rows.append({
                'date':            current_date,
                'home_team':       team1,
                'away_team':       team2,
                'home_score':      match_h,
                'away_score':      match_a,
                'competition':     competition,
                'comp_season':     season,
                'neutral':         False,
                'shootout_winner': winner,
            })
            continue

        # AET match (no penalties)
        am = _RE_AET.match(line)
        if am:
            rows.append({
                'date':            current_date,
                'home_team':       normalize_team(am.group(1)),
                'away_team':       normalize_team(am.group(2)),
                'home_score':      int(am.group(3)),
                'away_score':      int(am.group(4)),
                'competition':     competition,
                'comp_season':     season,
                'neutral':         False,
                'shootout_winner': None,
            })
            continue

        # Regular match
        mm = _RE_MATCH.match(line)
        if mm:
            rows.append({
                'date':            current_date,
                'home_team':       normalize_team(mm.group(1)),
                'away_team':       normalize_team(mm.group(2)),
                'home_score':      int(mm.group(3)),
                'away_score':      int(mm.group(4)),
                'competition':     competition,
                'comp_season':     season,
                'neutral':         False,
                'shootout_winner': None,
            })
            continue

        # ---- Old country-cup format fallbacks (Coppa Italia 2020-23 etc.) ----
        ocp = _RE_OLDCUP_PEN.match(line)
        if ocp:
            team1 = normalize_team(ocp.group(1))
            team2 = normalize_team(ocp.group(6))
            pen_h, pen_a   = int(ocp.group(2)), int(ocp.group(3))
            match_h, match_a = int(ocp.group(4)), int(ocp.group(5))
            winner = team1 if pen_h > pen_a else team2
            rows.append({
                'date':            current_date,
                'home_team':       team1,
                'away_team':       team2,
                'home_score':      match_h,
                'away_score':      match_a,
                'competition':     competition,
                'comp_season':     season,
                'neutral':         False,
                'shootout_winner': winner,
            })
            continue

        oca = _RE_OLDCUP_AET.match(line)
        if oca:
            rows.append({
                'date':            current_date,
                'home_team':       normalize_team(oca.group(1)),
                'away_team':       normalize_team(oca.group(4)),
                'home_score':      int(oca.group(2)),
                'away_score':      int(oca.group(3)),
                'competition':     competition,
                'comp_season':     season,
                'neutral':         False,
                'shootout_winner': None,
            })
            continue

        omm = _RE_OLDCUP_MATCH.match(line)
        if omm:
            rows.append({
                'date':            current_date,
                'home_team':       normalize_team(omm.group(1)),
                'away_team':       normalize_team(omm.group(4)),
                'home_score':      int(omm.group(2)),
                'away_score':      int(omm.group(3)),
                'competition':     competition,
                'comp_season':     season,
                'neutral':         False,
                'shootout_winner': None,
            })

    return rows

# ============================================================
# STEP 4 - BUILD MASTER GAME FILE
# ============================================================

print("Loading all game data...")

all_rows = []
for season in ALL_SEASONS:
    print(f"  Loading {season}...")
    season_year = int(season[:4])
    if season_year <= LAST_LEGACY_SEASON_YEAR:
        # 1992-93 -> 2010-11: engsoccerdata for both domestic and Champions League.
        _dom = load_domestic_engsoccerdata(season)
        # engsoccerdata skips some league-seasons (France 1994-95); fill any
        # league with no rows from football-data.co.uk.
        _missing = [lg for lg in FDCO_LEAGUE_CODES if lg not in {r['competition'] for r in _dom}]
        if _missing:
            print(f"  {season}: filling {', '.join(_missing)} from football-data.co.uk")
            _dom.extend(load_domestic_fdco(season, _missing))
        all_rows.extend(_dom)
        all_rows.extend(load_champs_engsoccerdata(season))
    else:
        # 2011-12 onward: original pipeline.
        all_rows.extend(load_domestic_fdco(season))
        if season_year == _cur_start:
            # Current season uses live sources because openfootball is unreliable
            # to absent during the live season:
            #   CL   -> football-data.org (free TIER_ONE covers it)
            #   UEL  -> Wikipedia (FDA free tier doesn't cover UEL; openfootball
            #           dropped el.txt starting 2025-26)
            #   UECL -> Wikipedia (same reasons as UEL)
            # Each falls back to openfootball on any failure.
            cl_rows = load_european_from_fda(season, 'Champions League', 'CL')
            if cl_rows is None:
                cl_rows = parse_european_txt(season, 'Champions League', 'cl.txt')
            all_rows.extend(cl_rows)
            uel_rows = load_european_from_wikipedia(season, 'Europa League', 'Europa_League')
            if uel_rows is None:
                uel_rows = parse_european_txt(season, 'Europa League', 'el.txt')
            all_rows.extend(uel_rows)
            if season_year >= 2021:
                conf_rows = load_european_from_wikipedia(season, 'Conference League', 'Conference_League')
                if conf_rows is None:
                    conf_rows = parse_european_txt(season, 'Conference League', 'conf.txt')
                all_rows.extend(conf_rows)
        else:
            # Historical seasons: openfootball files are stable, no need to swap.
            all_rows.extend(parse_european_txt(season, 'Champions League', 'cl.txt'))
            all_rows.extend(parse_european_txt(season, 'Europa League',    'el.txt'))
            if season_year >= 2021:
                all_rows.extend(parse_european_txt(season, 'Conference League', 'conf.txt'))
    # UEFA Cup / Europa League historical backfill: 2004-05 -> 2019-20.
    # openfootball coverage of EL only starts at 2020-21, so we layer in the
    # Wikipedia-scraped CSV for the gap. See scrape_el_uefacup.py.
    if 2004 <= season_year <= 2019:
        all_rows.extend(load_uefacup_historical(season))
    # Domestic cups (Phase 3a): engsoccerdata covers FA Cup pre-2018,
    # openfootball country repos cover the modern era for FA Cup, DFB-Pokal,
    # Copa del Rey, and Coppa Italia.
    if season_year <= 2017:
        all_rows.extend(load_facup_engsoccerdata(season))
    for cup_name, country_repo, txt_file, first_of in DOMESTIC_CUPS:
        if season_year >= first_of:
            repo_base = f'{OPENFOOTBALL_COUNTRY_BASE}/{country_repo}/master'
            all_rows.extend(parse_european_txt(season, cup_name, txt_file, repo_base=repo_base))
    # Domestic cups (Phase 3b): Wikipedia historical backfill for the gap
    # before openfootball coverage starts. cups_historical.csv only contains
    # rows for the relevant pre-openfootball years per cup, so we can call
    # for any season - empty-result calls are cheap (single dataframe filter).
    for cup_name, _, _, first_of in DOMESTIC_CUPS:
        if cup_name == 'FA Cup':
            continue  # FA Cup history is fully covered by engsoccerdata
        if season_year < first_of:
            all_rows.extend(load_cup_historical(season, cup_name))

df = pd.DataFrame(all_rows)
df = fix_awarded_rows(df)
for _c in ('home_team', 'away_team', 'shootout_winner'):
    if _c in df:
        df[_c] = df[_c].map(lambda n: canonical_team(n) if isinstance(n, str) else n)
df['date'] = pd.to_datetime(df['date'])
df.sort_values('date', inplace=True)
df.reset_index(drop=True, inplace=True)

# Warn on any games with unexpected nulls
null_scores = df[df['home_score'].isna() | df['away_score'].isna()]
if len(null_scores):
    print(f"  WARNING: {len(null_scores)} rows with missing scores - check loaders")

# Treat the committed games file as the persistent database: a run may ADD new
# games or CORRECT existing ones, but must never DELETE games we already have
# just because this run's live fetch came back short. ZIDANE reassembles the
# full history every run from mixed sources (openfootball, Wikipedia, FDA), and
# Wikipedia/FDA responses are not perfectly stable - a missed scrape would
# otherwise erase real history and desync the positional-id ratings cache.
# Fresh rows win for games present in both (so late-arriving scores land);
# DB-only games are preserved.
if os.path.exists('all_club_games.csv'):
    _prev = pd.read_csv('all_club_games.csv')
    _prev['date'] = pd.to_datetime(_prev['date'], errors='coerce')
    # Stored rows carry the names from when they were saved; re-map them so a
    # TEAM_NAME_MAP / SPLIT_CLUB_MERGES change renames history instead of
    # duplicating every game under the old and new names.
    _prev = fix_awarded_rows(_prev)
    for _c in ('home_team', 'away_team', 'shootout_winner'):
        if _c in _prev:
            _prev[_c] = _prev[_c].map(lambda n: canonical_team(n) if isinstance(n, str) else n)
    _key = ['date', 'home_team', 'away_team']
    _fresh = df.copy();  _fresh['_src_priority'] = 0
    _prevp = _prev.copy(); _prevp['_src_priority'] = 1
    _combined = pd.concat([_fresh, _prevp], ignore_index=True, sort=False)
    _combined = _combined.sort_values('_src_priority').drop_duplicates(subset=_key, keep='first')
    _fresh_keys = set(map(tuple, df[_key].astype(str).values))
    _preserved = sum(1 for k in map(tuple, _prev[_key].astype(str).values) if k not in _fresh_keys)
    if _preserved:
        print(f"[db-union] preserved {_preserved:,} games already in the database "
              f"that this run's fetch did not return (flaky source - not deleting history)")
    df = (_combined.drop(columns=['_src_priority'])
                   .sort_values('date').reset_index(drop=True))

# Source date errors, corrected on both fresh and stored rows (then de-duplicated).
DATE_FIXES = {
    # engsoccerdata dates the 2009-10 CL semifinal first leg (Inter 3-1
    # Barcelona) a year early.
    ('2009-04-20', 'FC Internazionale Milano', 'FC Barcelona'): '2010-04-20',
}
for (_bad, _h, _a), _good in DATE_FIXES.items():
    _m = (df['date'] == pd.Timestamp(_bad)) & (df['home_team'] == _h) & (df['away_team'] == _a)
    df.loc[_m, 'date'] = pd.Timestamp(_good)
df = df.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='first').sort_values('date').reset_index(drop=True)

df.to_csv('all_club_games.csv', index=False)
print(f"Master game file saved: {len(df)} rows")
pd.DataFrame(CL_SCHEDULE, columns=['date', 'home_team', 'away_team', 'stage', 'comp_season', 'kickoff']) \
    .to_csv('cl_schedule.csv', index=False)
print(f"CL fixtures still to play: {len(CL_SCHEDULE)}")
load_league_schedule_fda(f"{_cur_start}-{str(_cur_start + 1)[-2:]}")
pd.DataFrame(LEAGUE_SCHEDULE, columns=['date', 'kickoff', 'home_team', 'away_team', 'competition']) \
    .to_csv('league_schedule.csv', index=False)
print(f"League fixtures still to play: {len(LEAGUE_SCHEDULE)}")
_ko = pd.DataFrame([(d, h, a, k) for (d, h, a), k in LEAGUE_KICKOFFS.items()],
                   columns=['date', 'home_team', 'away_team', 'kickoff'])
if os.path.exists('league_kickoffs.csv'):
    _ko = pd.concat([pd.read_csv('league_kickoffs.csv'), _ko], ignore_index=True)
_ko.drop_duplicates(['date', 'home_team', 'away_team'], keep='last').sort_values(['date', 'home_team']) \
    .to_csv('league_kickoffs.csv', index=False)
print(f"League kickoffs on file: {_ko.drop_duplicates(['date', 'home_team', 'away_team']).shape[0]:,}")

# Label UCL knockout games via bracket walk (post-data-assembly, pre-ratings).
print("Labelling UCL knockout games via bracket walk...")
df = label_ucl_knockout(df)
_ucl_n = int(df['is_ucl_knockout'].sum())
print(f"  {_ucl_n:,} UCL knockout games labelled "
      f"(of {int((df['competition']=='Champions League').sum()):,} total UCL games)")

# ============================================================
# STEP 5 - HANDLE SHOOTOUTS / PENALTIES
# ============================================================
# Same logic as MESSI: when AET score is level and shootout_winner
# is set, override margin with +/- 0.5 for the winner.

df['raw_margin_home'] = df['home_score'] - df['away_score']

shootout_mask = (
    df['shootout_winner'].notna() &
    (df['raw_margin_home'] == 0)
)

df['margin_home'] = df['raw_margin_home'].astype(float)
df['margin_away'] = -df['margin_home']

df.loc[shootout_mask & (df['shootout_winner'] == df['home_team']), 'margin_home'] =  shootout_margin
df.loc[shootout_mask & (df['shootout_winner'] == df['home_team']), 'margin_away'] = -shootout_margin
df.loc[shootout_mask & (df['shootout_winner'] == df['away_team']), 'margin_home'] = -shootout_margin
df.loc[shootout_mask & (df['shootout_winner'] == df['away_team']), 'margin_away'] =  shootout_margin

# ============================================================
# STEP 6 - MARGIN CAP
# ============================================================

df['margin_home'] = df['margin_home'].clip(-margin_cap, margin_cap)
df['margin_away'] = -df['margin_home']

# ============================================================
# STEP 7 - HOME FIELD ADJUSTMENT
# ============================================================

df['hfa'] = np.where(df['neutral'] == True, 0, home_field_adv)
df['adj_margin_home'] = df['margin_home'] - df['hfa']
df['adj_margin_away'] = -df['adj_margin_home']

# ============================================================
# STEP 8 - WIN FLAGS AND SEASON LABELS
# ============================================================

df['home_win'] = np.where(
    df['margin_home'] > 0, 1,
    np.where(df['margin_home'] == 0, 0.5, 0)
)
df['away_win'] = 1 - df['home_win']

def date_to_season(d):
    if d.month >= 8:
        return f"{d.year}-{str(d.year + 1)[-2:]}"
    return f"{d.year - 1}-{str(d.year)[-2:]}"

df['season'] = df['date'].apply(date_to_season)

# ============================================================
# STEP 9 - DATE IDs FOR ROLLING WINDOW
# ============================================================

df['grouped_date_id'] = df.groupby('date').ngroup() + 1

# ============================================================
# BUILD LAST MATCH STRINGS
# ============================================================
# Format: "W vs. Real Madrid CF 2-1 (Champions League)"
#         "L @ Liverpool FC 0-3 (EPL)"

df['home_score_int'] = pd.to_numeric(df['home_score'], errors='coerce')
df['away_score_int'] = pd.to_numeric(df['away_score'], errors='coerce')
df = df.dropna(subset=['home_score_int', 'away_score_int']).copy()
df['home_score_int'] = df['home_score_int'].astype(int)
df['away_score_int'] = df['away_score_int'].astype(int)

df['home_result_flag'] = np.where(df['home_win'] == 1, 'W', np.where(df['home_win'] == 0.5, 'D', 'L'))
df['away_result_flag'] = np.where(df['away_win'] == 1, 'W', np.where(df['away_win'] == 0.5, 'D', 'L'))

df['home_last_match'] = (
    df['home_result_flag'] + ' ' +
    df['home_score_int'].map(str) + '-' + df['away_score_int'].map(str) +
    ' vs. ' + df['away_team'] +
    ' (' + df['competition'] + ')'
)
df['away_last_match'] = (
    df['away_result_flag'] + ' ' +
    df['away_score_int'].map(str) + '-' + df['home_score_int'].map(str) +
    ' @ ' + df['home_team'] +
    ' (' + df['competition'] + ')'
)

lastmatch_home = df[['date', 'season', 'home_team', 'home_last_match']].copy()
lastmatch_home.columns = ['date', 'season', 'name', 'last_match']
lastmatch_away = df[['date', 'season', 'away_team', 'away_last_match']].copy()
lastmatch_away.columns = ['date', 'season', 'name', 'last_match']
lastmatch_df = pd.concat([lastmatch_home, lastmatch_away]).reset_index(drop=True)
lastmatch_df['date'] = pd.to_datetime(lastmatch_df['date']).dt.date

# ============================================================
# STEP 10 - ROLLING FAKERONJAN WLS RATINGS (ZIDANE RATINGS)
# ============================================================
# One snapshot per game-day, rolling 200-game-day window,
# linear recency weighting by game days (not calendar days).
# Breaks and international windows do not count against recency.
# No tournament weights - all club games are competitive by definition.
# Incremental: skips date IDs already in zidane_ratings.csv.gz.
# Stored gzipped because the uncompressed file exceeds GitHub's 100MB
# per-file limit once the historical backfill is included.

print("Starting ZIDANE rating calculations...")

# ── Big-5 game filter ──────────────────────────────────────────────────────────
# A team is "Big 5" for a given season if they appeared in any of the 5 top
# domestic leagues that season (EPL, La Liga, Bundesliga, Serie A, Ligue 1).
# We drop the team's promotion/relegation history - what matters is whether
# the team was a Big-5 league member during the season the game took place.
#
# fakeronjan WLS then runs ONLY on games where BOTH teams are Big 5 in the game's
# season. CL/EL group games between Big-5 sides survive; qualifying-round
# matches against minnows (Maltese, Faroese, etc.) are dropped. Domestic
# cup matches against lower-division teams are dropped. Big-5-vs-Big-5
# cup matches survive.
#
# Net effect: cleaner rating signal, no need for post-hoc re-centering, and
# the network is naturally 0-centered around the Big-5 mean by construction.
print("Building per-season Big-5 team set...")
BIG5_LEAGUES = set(FDCO_LEAGUE_CODES.keys())
_big5_by_season = {}
_big5_dom_games = df[df['competition'].isin(BIG5_LEAGUES)]
for season, sg in _big5_dom_games.groupby('season'):
    teams = set(sg['home_team']).union(set(sg['away_team']))
    _big5_by_season[season] = teams

def _is_big5_game(row):
    teams = _big5_by_season.get(row['season'], set())
    return (row['home_team'] in teams) and (row['away_team'] in teams)

df['_is_big5_game'] = df.apply(_is_big5_game, axis=1)
print(f"  {df['_is_big5_game'].sum():,} of {len(df):,} games are Big-5 vs Big-5")

max_date_id = int(df['grouped_date_id'].max())

try:
    zidane_df = pd.read_csv('zidane_ratings.csv.gz')
except FileNotFoundError:
    zidane_df = None
    print("No existing ratings - running full history from scratch.")

# Cache-validity guard: ranking_id is positional (groupby('date').ngroup()+1),
# so when the scraped game-date set changes size (e.g. a historical date drops
# out), every later date's id shifts and the cache silently desyncs from real
# dates - the skip logic then stops emitting new game-days and ratings freeze.
# Verify the cached id->date mapping still matches current games; on any
# mismatch, discard the cache and rebuild from scratch.
if zidane_df is not None:
    cur_id_date = (df.drop_duplicates('grouped_date_id')
                     .set_index('grouped_date_id')['date']
                     .dt.strftime('%Y-%m-%d').to_dict())
    cache_id_date = (zidane_df.drop_duplicates('ranking_id')
                       .set_index('ranking_id')['ranking_date']
                       .astype(str).str.slice(0, 10).to_dict())
    mismatches = sum(1 for rid, d in cache_id_date.items()
                     if cur_id_date.get(rid) != d)
    if mismatches:
        print(f"  cache desynced from current game dates "
              f"({mismatches:,} ranking_id<->date mismatches) - full rebuild from scratch")
        zidane_df = None

if zidane_df is None:
    zidane_df = pd.DataFrame(columns=['ranking_id', 'ranking_date', 'season', 'name', 'rating', 'rank'])
    max_ranked = -1
    min_ranked = -1
else:
    all_ids = sorted(zidane_df['ranking_id'].unique())
    if len(all_ids) > RECOMPUTE_TAIL_DAYS:
        tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
        n_dropped = int((zidane_df['ranking_id'] >= tail_threshold).sum())
        zidane_df = zidane_df[zidane_df['ranking_id'] < tail_threshold].copy()
        print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
              f"({n_dropped:,} rows dropped from cache for late-arriving-data refresh)")
    max_ranked = int(zidane_df['ranking_id'].max()) if not zidane_df.empty else -1
    min_ranked = int(zidane_df['ranking_id'].min()) if not zidane_df.empty else -1
    if max_ranked >= 0:
        print(f"Existing ratings found. Ranked IDs: {min_ranked} to {max_ranked}")

last_printed_ym = None

for i in range(1, max_date_id + 1):

    if min_ranked <= i <= max_ranked:
        continue

    current_date = df.loc[df['grouped_date_id'] == i, 'date'].max()

    working_df = df.loc[
        (df['grouped_date_id'] >= i - window_game_days + 1) &
        (df['grouped_date_id'] <= i) &
        (df['_is_big5_game'])
    ].copy()

    if len(working_df) < 10:
        continue

    working_df['game_days_ago'] = i - working_df['grouped_date_id']
    working_df['date_weight']   = 1 - (working_df['game_days_ago'] / window_game_days)
    # UCL boost: cross-league games carry rare-but-informative signal.
    # Knockout games (R16+) get an even bigger boost; identification is via
    # bracket walk so it handles COVID 2019-20 Lisbon and 2024-25+ playoff round.
    ucl_mask    = working_df['competition'] == 'Champions League'
    is_knockout = working_df['is_ucl_knockout'].fillna(False)
    working_df.loc[ucl_mask & ~is_knockout, 'date_weight'] *= UCL_GROUP_WEIGHT
    working_df.loc[ucl_mask &  is_knockout, 'date_weight'] *= UCL_KNOCKOUT_WEIGHT

    # KEEP draws: a draw between mismatched teams is signal (the WLS row
    # rating_home - rating_away = adj_margin pulls them together). The old
    # `adj_margin_home != 0` filter was a vestigial rankit-port carryover that
    # silently dropped neutral-site regulation draws (neutral games get hfa=0,
    # so a neutral draw is the only adj_margin_home == 0 case). Negligible for
    # club soccer (neutral = cup finals, which resolve via shootout and stay
    # in), but it was the same bug that broke MESSI on neutral WC draws.
    # Removed 2026-06-18.
    if len(working_df) < 10:
        continue

    current_ym = current_date.strftime('%Y-%m')
    if current_ym != last_printed_ym:
        pct = round(100 * i / max_date_id)
        print(f"  Ratings: {current_date.strftime('%B %Y')} ({pct}% complete)")
        last_printed_ym = current_ym

    try:
        ranked = _solve_wls(working_df)

        if ranked['rating'].isna().any() or np.isinf(ranked['rating']).any():
            continue

        # Offense/defense split on the same window, re-anchored so that
        # rating_o + rating_d == the solved rating. delta is per team: adding it
        # to both sides keeps the attack-vs-defense lean while pinning the level
        # to the rating. sum(delta) = 0, so both vectors stay zero-sum. (rank_o /
        # rank_d are renumbered within each snapshot after the games filter,
        # alongside rank, below.)
        ranked_od = _solve_wls_od(working_df, off_share=od_off_share, goal_cap=od_goal_cap)
        ranked = ranked.merge(ranked_od, on='name', how='left')
        delta = (ranked['rating'] - ranked['rating_o'] - ranked['rating_d']) / 2.0
        ranked['rating_o'] = ranked['rating_o'] + delta
        ranked['rating_d'] = ranked['rating_d'] + delta
        ranked['rank_o'] = ranked['rating_o'].rank(ascending=False, method='min').astype(int)
        ranked['rank_d'] = ranked['rating_d'].rank(ascending=False, method='min').astype(int)

        ranked['ranking_id']   = i
        ranked['ranking_date'] = current_date.date()
        ranked['season']       = date_to_season(current_date)

        home_gp = working_df.groupby('home_team').size().reset_index(name='gp_home')
        away_gp = working_df.groupby('away_team').size().reset_index(name='gp_away')
        home_gp.columns = ['name', 'gp_home']
        away_gp.columns = ['name', 'gp_away']
        gp = pd.merge(home_gp, away_gp, on='name', how='outer').fillna(0)
        gp['games_played'] = (gp['gp_home'] + gp['gp_away']).astype(int)
        ranked = pd.merge(ranked, gp[['name', 'games_played']], on='name', how='left')
        ranked['games_played'] = ranked['games_played'].fillna(0).astype(int)

        zidane_df = pd.concat([zidane_df, ranked], axis=0, sort=False).reset_index(drop=True)

    except Exception as e:
        print(f"  Skipping date ID {i} due to solver error: {e}")
        continue

zidane_df.sort_values(['ranking_id', 'name'], inplace=True)
zidane_df.drop_duplicates(keep='first', inplace=True)
# Subset-aware dedup. ranking_id is just grouped_date_id within a run, but the
# grouped_date_id assignment can shift between runs (e.g., when new
# competitions like UEL/UECL Wikipedia backfill add game-days earlier in the
# timeline, every later grouped_date_id shifts forward). After such a shift,
# the cache can hold stale (ranking_id, ranking_date) pairs whose dates now
# overlap with newly-computed ranking_ids. Keep the highest ranking_id per
# (ranking_date, name) so the freshest snapshot wins.
n_before = len(zidane_df)
zidane_df.sort_values(['ranking_date', 'ranking_id'], inplace=True)
zidane_df = zidane_df.drop_duplicates(subset=['ranking_date', 'name'], keep='last')
zidane_df.sort_values(['ranking_id', 'name'], inplace=True)
n_after = len(zidane_df)
if n_after < n_before:
    print(f"  Subset-aware dedup: dropped {n_before - n_after:,} stale rows from prior-shape cache")
zidane_df['ranking_date'] = pd.to_datetime(zidane_df['ranking_date']).dt.date
zidane_df.to_csv('zidane_ratings.csv.gz', index=False, compression='gzip')
print("zidane_ratings.csv.gz saved!")

# ============================================================
# STEP 10b - COMPUTE STANDINGS BY COMPETITION
# ============================================================
# One row per team × season × competition: GP/W/D/L/GF/GA/GD/Pts.
# Covers all five domestic leagues, Champions League, and Europa League.

print("Computing standings...")

# League tables use each league's own season calendar (zidane_seasons): the
# date rule misfiles July kickoffs and the COVID-delayed 2019-20 finishes.
from zidane_seasons import league_season_labels
_table = df.copy()
_lg = _table['competition'].isin(BIG5_LEAGUES)
_table.loc[_lg, 'season'] = league_season_labels(_table.loc[_lg])

# Build a team-perspective view (one row per team per game)
home_view = _table[['season', 'competition', 'home_team', 'away_team',
                'home_score_int', 'away_score_int', 'home_win']].copy()
home_view.columns = ['season', 'competition', 'team', 'opponent', 'gf', 'ga', 'result']

away_view = _table[['season', 'competition', 'away_team', 'home_team',
                'away_score_int', 'home_score_int', 'away_win']].copy()
away_view.columns = ['season', 'competition', 'team', 'opponent', 'gf', 'ga', 'result']

team_view = pd.concat([home_view, away_view], ignore_index=True)
team_view['w'] = (team_view['result'] == 1  ).astype(int)
team_view['d'] = (team_view['result'] == 0.5).astype(int)
team_view['l'] = (team_view['result'] == 0  ).astype(int)

standings_df = (
    team_view
    .groupby(['season', 'competition', 'team'])
    .agg(gp=('gf', 'count'), w=('w', 'sum'), d=('d', 'sum'),
         l=('l', 'sum'), gf=('gf', 'sum'), ga=('ga', 'sum'))
    .reset_index()
)
standings_df['gd']  = standings_df['gf'] - standings_df['ga']
# Leagues used 2 points for a win until the mid-1990s (zidane_rules); cups
# and Europe keep 3.
from zidane_rules import points_per_win, ordered_table
_ppw = [points_per_win(c, s) if c in BIG5_LEAGUES else 3
        for c, s in zip(standings_df['competition'], standings_df['season'])]
standings_df['pts'] = standings_df['w'] * pd.Series(_ppw, index=standings_df.index) + standings_df['d']
standings_df = standings_df.sort_values(
    ['season', 'competition', 'pts', 'gd', 'gf'],
    ascending=[True, True, False, False, False]
)

standings_df.to_csv('zidane_standings.csv', index=False)
print(f"zidane_standings.csv saved! ({len(standings_df)} rows)")

# ============================================================
# STEP 10c - DETECT COMPETITION FINISHES
# ============================================================

print("Detecting competition finishes...")

# COVID 2019-20: Copa del Rey final was deferred 10 months to 2021-04-03 -
# the lone case where the CL Final wasn't the last game of the European
# club season. Every other year (post-1999 format), the CL Final closes
# the calendar, so we anchor the season-complete gate to its actual game
# date pulled from the games data.
SEASON_COMPLETE_OVERRIDES = {
    '2019-20': date(2021, 5, 1),
}

_cl_final_date_by_comp_season = (
    df[df['competition'] == 'Champions League']
    .dropna(subset=['comp_season'])
    .groupby('comp_season')['date']
    .max()
    .dt.date
    .to_dict()
)

# For the live current season, the "max CL game date" above is just the
# latest game we've scraped so far (e.g. League Phase matchday 1 in
# September) - NOT the actual Final, which won't happen until next May/June.
# Since today is always past whatever we've scraped, trusting that max date
# flips season_is_complete true the moment any current-season CL game lands.
# STEP 4 sources the live season's CL games from football-data.org, which
# tags the real Final via `neutral` (only the FINAL-stage game sets it
# True) - so for that one season, require an actual neutral=True row before
# treating the max date as the Final. Historical seasons never set
# `neutral` (openfootball doesn't track it) but are always fully complete
# by the time they're in the data, so the plain max-date shortcut stays
# correct for them.
_current_live_season = make_season(_cur_start)
if _current_live_season in _cl_final_date_by_comp_season:
    _real_final_played = (
        (df['competition'] == 'Champions League') &
        (df['comp_season'] == _current_live_season) &
        (df['neutral'] == True)
    ).any()
    if not _real_final_played:
        del _cl_final_date_by_comp_season[_current_live_season]


def season_is_complete(season_str):
    """Season is complete once today is past its CL Final game date.
    Falls back to False (not complete) if no CL Final date is known -
    in-progress current season, future seasons, or anomaly cases."""
    if season_str in SEASON_COMPLETE_OVERRIDES:
        return date.today() > SEASON_COMPLETE_OVERRIDES[season_str]
    cl_final = _cl_final_date_by_comp_season.get(season_str)
    if cl_final is None:
        return False
    return date.today() > cl_final

domestic_records = []
cl_records       = []
el_records       = []
cup_records      = []   # Phase 3: domestic cup champion / runner-up

# --- Domestic leader / champion ---
# Complete seasons: label top 2 as Champion / Runner-Up.
# In-progress seasons: label as 1st / 2nd (no trophy awarded yet).
dom_std = standings_df[standings_df['competition'].isin(FDCO_LEAGUE_CODES.keys())].copy()
for (season, competition), group in dom_std.groupby(['season', 'competition']):
    # The league's own tiebreakers (head-to-head first in La Liga and Serie A).
    _lg_games = _table[(_table['competition'] == competition) & (_table['season'] == season)]
    _lg_games = pd.DataFrame({'home_team': _lg_games['home_team'], 'away_team': _lg_games['away_team'],
                              'home_score': _lg_games['home_score_int'], 'away_score': _lg_games['away_score_int']})
    _order = ordered_table(_lg_games, competition, season)['team'].tolist()
    group = group.set_index('team').loc[[t for t in _order if t in set(group['team'])]].reset_index()
    complete = season_is_complete(season)
    labels = ['Champion', 'Runner-Up'] if complete else ['1st', '2nd']
    for i, label in enumerate(labels):
        if i < len(group):
            domestic_records.append({
                'season': season, 'team': group.iloc[i]['team'],
                'domestic_finish': label,
            })

# --- CL / EL champion / runner-up ---
# Group by comp_season (the source file folder, e.g. "2019-20") not the
# computed date season. This fixes the 2019-20 Lisbon/Frankfurt bubble:
# those finals were played in August 2020, which date_to_season labels
# "2020-21", but they belong to the 2019-20 competition season.
# Skip any comp_season that is not yet complete - no champion until the
# final has been played.
for competition, records, col in [
    ('Champions League', cl_records, 'cl_finish'),
    ('Europa League',    el_records, 'el_finish'),
]:
    comp_df = df[df['competition'] == competition].dropna(subset=['comp_season']).copy()
    for comp_season, sdf in comp_df.groupby('comp_season'):
        if not season_is_complete(comp_season):
            continue  # final not yet played

        last_date = sdf['date'].max()
        final = sdf[sdf['date'] == last_date].iloc[-1]
        home, away, margin = final['home_team'], final['away_team'], final['margin_home']

        if margin > 0:
            champion, runner_up = home, away
        elif margin < 0:
            champion, runner_up = away, home
        else:
            sw = final.get('shootout_winner')
            if pd.notna(sw):
                champion  = sw
                runner_up = away if sw == home else home
            else:
                continue  # final result unknown (CL JSON lacks pen data)

        records.append({'season': comp_season, 'team': champion,  col: 'Champion'})
        records.append({'season': comp_season, 'team': runner_up, col: 'Runner-Up'})

# --- Domestic cup champion / runner-up (Phase 3) ---
# Handles 2-leg finals via aggregate: find the last match of comp_season,
# look at all matches between those same two teams in the trailing 21 days,
# sum the goals. Higher aggregate wins. Ties resolve via shootout_winner
# on the second leg, then by away-goals rule (latest leg's away goals).
DOMESTIC_CUP_NAMES = ['FA Cup', 'DFB-Pokal', 'Copa del Rey', 'Coppa Italia']
for cup in DOMESTIC_CUP_NAMES:
    cup_df = df[df['competition'] == cup].dropna(subset=['comp_season']).copy()
    for comp_season, sdf in cup_df.groupby('comp_season'):
        if not season_is_complete(comp_season):
            continue
        # Older Wikipedia cup pages occasionally include "see also" entries
        # from the next season (Oct of year+1). Filter to dates within the
        # cup season's natural range before identifying the final.
        season_start = pd.Timestamp(int(comp_season[:4]), 7, 1)
        season_end   = pd.Timestamp(int(comp_season[:4]) + 1, 7, 1)
        sdf = sdf[(sdf['date'] >= season_start) & (sdf['date'] < season_end)]
        if sdf.empty:
            continue
        last_date = sdf['date'].max()
        last_match = sdf[sdf['date'] == last_date].iloc[-1]
        team_a = last_match['home_team']
        team_b = last_match['away_team']
        # Pull all matches between these two teams in the final 21 days
        from datetime import timedelta
        window_start = last_date - pd.Timedelta(days=21)
        ties = sdf[
            (sdf['date'] >= window_start) &
            (((sdf['home_team'] == team_a) & (sdf['away_team'] == team_b)) |
             ((sdf['home_team'] == team_b) & (sdf['away_team'] == team_a)))
        ]
        # Sum goals from team_a perspective
        a_goals = 0
        b_goals = 0
        a_away_goals = 0
        b_away_goals = 0
        for _, m in ties.iterrows():
            if m['home_team'] == team_a:
                a_goals += m['home_score']; b_goals += m['away_score']
                b_away_goals += m['away_score']
            else:
                a_goals += m['away_score']; b_goals += m['home_score']
                a_away_goals += m['away_score']
        if a_goals > b_goals:
            champion, runner_up = team_a, team_b
        elif b_goals > a_goals:
            champion, runner_up = team_b, team_a
        else:
            sw = last_match.get('shootout_winner')
            if pd.notna(sw) and sw:
                champion = sw
                runner_up = team_b if sw == team_a else team_a
            elif a_away_goals > b_away_goals:
                champion, runner_up = team_a, team_b
            elif b_away_goals > a_away_goals:
                champion, runner_up = team_b, team_a
            else:
                continue  # truly indeterminate
        cup_records.append({'season': comp_season, 'team': champion,  'cup_finish': 'Champion',  'cup': cup})
        cup_records.append({'season': comp_season, 'team': runner_up, 'cup_finish': 'Runner-Up', 'cup': cup})

domestic_finish_df = pd.DataFrame(domestic_records) if domestic_records else pd.DataFrame(columns=['season', 'team', 'domestic_finish'])
cl_finish_df       = pd.DataFrame(cl_records)       if cl_records       else pd.DataFrame(columns=['season', 'team', 'cl_finish'])
el_finish_df       = pd.DataFrame(el_records)       if el_records       else pd.DataFrame(columns=['season', 'team', 'el_finish'])
cup_finish_df      = pd.DataFrame(cup_records)      if cup_records      else pd.DataFrame(columns=['season', 'team', 'cup_finish', 'cup'])
# For merging into ratings: collapse to a single domestic_cup_finish column
# (a team only ever wins one domestic cup per season since each team belongs
# to one league/country, so the per-team-per-season collapse is safe).
if not cup_finish_df.empty:
    cup_simple_df = cup_finish_df.rename(columns={'cup_finish': 'domestic_cup_finish'})[['season', 'team', 'domestic_cup_finish']]
else:
    cup_simple_df = pd.DataFrame(columns=['season', 'team', 'domestic_cup_finish'])

# Validation print - spot check before merging
print(f"\n  {'Season':<10} {'Domestic Champions'}")
print(f"  {'-'*55}")
for _, row in domestic_finish_df[domestic_finish_df['domestic_finish'] == 'Champion'].sort_values('season').iterrows():
    print(f"  {row['season']:<10} {row['team']}")

all_comp_seasons = sorted(set(cl_finish_df['season'].tolist() + el_finish_df['season'].tolist()))
print(f"\n  {'Season':<10} {'CL Champion':<35} {'EL Champion'}")
print(f"  {'-'*75}")
for season in all_comp_seasons:
    cl_row = cl_finish_df[(cl_finish_df['season'] == season) & (cl_finish_df['cl_finish'] == 'Champion')]
    el_row = el_finish_df[(el_finish_df['season'] == season) & (el_finish_df['el_finish'] == 'Champion')]
    cl_name = cl_row['team'].values[0] if len(cl_row) else '(in progress)'
    el_name = el_row['team'].values[0] if len(el_row) else '(no data)'
    print(f"  {season:<10} {cl_name:<35} {el_name}")

# Validation print: domestic cup champions per season
if not cup_finish_df.empty:
    print(f"\n  {'Season':<10} {'FA Cup':<26} {'DFB-Pokal':<26} {'Copa del Rey':<28} {'Coppa Italia'}")
    print(f"  {'-'*112}")
    cup_seasons = sorted(cup_finish_df['season'].unique())
    for season in cup_seasons:
        names = []
        for cup in DOMESTIC_CUP_NAMES:
            r = cup_finish_df[(cup_finish_df['season']==season) & (cup_finish_df['cup']==cup) & (cup_finish_df['cup_finish']=='Champion')]
            names.append(r['team'].values[0] if len(r) else '-')
        print(f"  {season:<10} {names[0]:<26} {names[1]:<26} {names[2]:<28} {names[3]}")

# ============================================================
# STEP 11 - MERGE INTO FINAL OUTPUT
# ============================================================

print("\nBuilding final output file...")

final_df = zidane_df.copy()
final_df.rename(columns={'ranking_date': 'date'}, inplace=True)
final_df['date'] = pd.to_datetime(final_df['date'])

# Most recent snapshot flag
latest_id = final_df['ranking_id'].max()
final_df['most_recent'] = np.where(final_df['ranking_id'] == latest_id, 1, 0)

# League membership: the domestic competition a team most recently appeared in.
# Uses both home and away appearances for robustness.
dom_games = df[df['competition'].isin(FDCO_LEAGUE_CODES.keys())].copy()
league_home = dom_games[['date', 'home_team', 'competition']].rename(columns={'home_team': 'name'})
league_away = dom_games[['date', 'away_team', 'competition']].rename(columns={'away_team': 'name'})
league_lookup = (
    pd.concat([league_home, league_away])
    .sort_values('date')
    .groupby('name')['competition']
    .last()
    .reset_index()
    .rename(columns={'competition': 'league'})
)
final_df = pd.merge(final_df, league_lookup, on='name', how='left')
final_df['league'] = final_df['league'].fillna('European/Other')

# Last match string via merge_asof. Forward-fills the most recent result
# WITHIN the same team's same season - at the start of a new season, teams
# that haven't played yet correctly show empty rather than their previous-
# season finals/cup match. Achieved by including season in the merge `by`.
lastmatch_df_sorted = lastmatch_df.copy()
lastmatch_df_sorted['date'] = pd.to_datetime(lastmatch_df_sorted['date'])
lastmatch_df_sorted = lastmatch_df_sorted.sort_values('date')

# Normalize the merge_asof 'by' keys to a consistent dtype. On a full rebuild
# zidane_df is seeded from an empty pd.DataFrame(columns=[...]) (object dtype),
# so concat downcasts 'name'/'season' to object, while lastmatch's come from
# read_csv (str dtype under pandas-3 infer_string). merge_asof requires the
# 'by' keys to match exactly.
for _f in (final_df, lastmatch_df_sorted):
    _f['name']   = _f['name'].astype(str)
    _f['season'] = _f['season'].astype(str)

final_df = final_df.sort_values('date')
final_df = pd.merge_asof(
    final_df,
    lastmatch_df_sorted.rename(columns={'date': 'match_date'}),
    left_on='date',
    right_on='match_date',
    by=['name', 'season'],
    direction='backward'
)
final_df['last_match']      = final_df['last_match'].fillna('')
final_df['last_match_date'] = final_df['match_date'].dt.date
final_df.drop(columns=['match_date'], inplace=True)
final_df['date'] = final_df['date'].dt.date

final_df['is_game_day'] = np.where(final_df['date'] == final_df['last_match_date'], 1, 0)

final_df.rename(columns={'name': 'team'}, inplace=True)

# Finish-flag merges happen AFTER the season-patch step below - otherwise
# the COVID-bubble Aug-2020 CL final row keeps its date_to_season "2020-21"
# label at merge time and gets no flags, even though it later gets patched
# back to "2019-20". See "season_patch" block below.

# is_cl_final_day - snapshot falls on the CL final date for that comp season.
# Uses the actual game date (not computed season) to handle the 2019-20 bubble.
cl_final_date_set = set(
    df[df['competition'] == 'Champions League']
    .dropna(subset=['comp_season'])
    .groupby('comp_season')['date']
    .max()
    .dt.date
    .values
)
final_df['is_cl_final_day'] = np.where(final_df['date'].isin(cl_final_date_set), 1, 0)

# is_domestic_final_day - snapshot falls on the last day of that team's
# own domestic league for that season. Per-league, per-season.
dom_final_dates = (
    dom_games.groupby(['competition', 'season'])['date']
    .max()
    .dt.date
    .reset_index()
    .rename(columns={'competition': 'league', 'date': 'dom_final_date'})
)
final_df = pd.merge(final_df, dom_final_dates, on=['league', 'season'], how='left')
final_df['is_domestic_final_day'] = np.where(
    final_df['date'] == final_df['dom_final_date'], 1, 0
)
final_df.drop(columns=['dom_final_date'], inplace=True)

# is_end_of_season - fires on the true end of each sport-season: the latest date
# across domestic leagues AND CL/EL finals, where CL/EL is matched by comp_season
# (not date_to_season). This correctly places the 2019-20 COVID bubble CL final
# (August 23, 2020) in the "2019-20" season rather than "2020-21".
#
# We also patch the `season` label on any rows whose EOS date falls outside the
# date_to_season boundary (i.e. the August 2020 bubble), so that the season
# column remains consistent with the EOS flag.
dom_season_max = dom_games.groupby('season')['date'].max().rename('dom_end')
euro_games_df  = df[df['competition'].isin(['Champions League', 'Europa League', 'Conference League'])].dropna(subset=['comp_season'])
euro_season_max = euro_games_df.groupby('comp_season')['date'].max().rename('euro_end')
season_bounds = (
    pd.merge(dom_season_max, euro_season_max, left_index=True, right_index=True, how='outer')
    .assign(true_eos=lambda x: x[['dom_end', 'euro_end']].max(axis=1))
)
season_bounds.index.name = 'sport_season'
season_bounds = season_bounds.reset_index()

# Build date → sport_season mapping (one EOS date per sport-season)
eos_map = (
    season_bounds.dropna(subset=['true_eos'])
    .assign(eos_date=lambda x: pd.to_datetime(x['true_eos']).dt.date)
    [['sport_season', 'eos_date']]
    .set_index('eos_date')['sport_season']
)

# Patch `season` on rows where the EOS date falls in a different date_to_season year
# (e.g. August 23, 2020 has date_to_season="2020-21" but belongs to sport-season "2019-20")
final_df['date'] = pd.to_datetime(final_df['date']).dt.date
eos_date_to_sport_season = eos_map.to_dict()
season_patch = {d: s for d, s in eos_date_to_sport_season.items() if date_to_season(pd.Timestamp(d)) != s}
for patch_date, correct_season in season_patch.items():
    final_df.loc[final_df['date'] == patch_date, 'season'] = correct_season

# Per-team end-of-season: flag each team's last actual game-day in
# that sport-season, not the global sport-season EOS date. The old
# global approach broke COVID 2019-20: it set EOS to Aug 23 (CL final)
# for every team in that sport-season, so Liverpool - whose last EPL
# game was July 26 - got a snapshot 28 days after they stopped playing.
# Their rolling-window rating decayed during that dead period (other
# teams' Lisbon UCL knockout games kept entering the window with full
# recency weight while Liverpool's results stayed frozen), dropping
# them from rank #1 to rank #51 and rating +0.35 → -0.06.
#
# The season-patch logic above still uses eos_map to correct the
# `season` label on bubble dates (Aug 2020 = "2019-20" not "2020-21").
# That label patch and the EOS flag are now decoupled.
team_last_gameday = (
    final_df[final_df['is_game_day'] == 1]
    .groupby(['team', 'season'])['date']
    .max()
    .reset_index()
    .rename(columns={'date': '_team_eos_date'})
)
final_df = final_df.merge(team_last_gameday, on=['team', 'season'], how='left')
final_df['is_end_of_season'] = (final_df['date'] == final_df['_team_eos_date']).astype(int)
final_df = final_df.drop(columns=['_team_eos_date'])

# Merge finish flags (post-season-patch - see comment above merge sites that
# used to live before this block). Doing it here ensures the bubble-final
# rows get their correct season's flags applied.
final_df = pd.merge(final_df, domestic_finish_df, on=['season', 'team'], how='left')
final_df = pd.merge(final_df, cl_finish_df,       on=['season', 'team'], how='left')
final_df = pd.merge(final_df, el_finish_df,       on=['season', 'team'], how='left')
final_df = pd.merge(final_df, cup_simple_df,      on=['season', 'team'], how='left')
final_df['domestic_finish']     = final_df['domestic_finish'].fillna('')
final_df['cl_finish']           = final_df['cl_finish'].fillna('')
final_df['el_finish']           = final_df['el_finish'].fillna('')
final_df['domestic_cup_finish'] = final_df['domestic_cup_finish'].fillna('')

# Final column order
final_df = final_df[[
    'ranking_id', 'date', 'season', 'team', 'league',
    'rating', 'rank',
    'rating_o', 'rank_o', 'rating_d', 'rank_d',
    'games_played',
    'domestic_finish', 'cl_finish', 'el_finish', 'domestic_cup_finish',
    'is_cl_final_day', 'is_domestic_final_day', 'is_end_of_season',
    'last_match_date', 'last_match', 'is_game_day',
    'most_recent',
]]

final_df.sort_values(['ranking_id', 'rank'], inplace=True)
final_df.drop_duplicates(keep='first', inplace=True)

# Domestic-membership filter (2026-09-13, replaces a flat games_played>=min_games
# cut). The old cut conflated "signal quality" (early-season sparse data) with
# "league membership" (a hard per-season fact): a relegated club's rating
# lingered for ~min_games snapshots after relegation because its rolling
# window was still full of last season's games, while a freshly promoted club
# was invisible for its first ~min_games games despite being a real,
# currently-playing top-flight team.
#
# Fix: a team that IS a Big-5 domestic member for its row's own season
# (_big5_by_season, already computed above for the WLS network filter) always
# survives, regardless of games_played - this drops relegated clubs the
# instant their season has zero Big-5 games, and surfaces promoted clubs from
# their first game. A team that has NEVER been a Big-5 domestic member in any
# season (pure European-competition crashers, e.g. a Portuguese or Scottish
# side reaching a CL/EL group stage) still needs the old rolling-window bar,
# since per-season "membership" isn't a meaningful concept for them.
_all_big5_domestic_teams = set().union(*_big5_by_season.values()) if _big5_by_season else set()
final_df['_big5_member_this_season'] = final_df.apply(
    lambda r: r['team'] in _big5_by_season.get(r['season'], set()), axis=1
)
final_df['_ever_big5_domestic'] = final_df['team'].isin(_all_big5_domestic_teams)
final_df = final_df[
    final_df['_big5_member_this_season']
    | (~final_df['_ever_big5_domestic'] & (final_df['games_played'] >= min_games))
]
final_df.drop(columns=['_big5_member_this_season', '_ever_big5_domestic'], inplace=True)

# Renumber ranks contiguously within each snapshot after filtering.
# (fakeronjan WLS input is now restricted to Big-5-vs-Big-5 games, so the network
# is naturally 0-centered around the Big-5 mean by construction - no
# post-hoc re-centering needed.)
final_df['rank'] = (
    final_df.groupby('ranking_id')['rating']
    .rank(ascending=False, method='min')
    .astype(int)
)
# Renumber the O/D ranks within each snapshot too, so OFF/DEF ranks match the
# filtered displayed set (same as the overall rank above).
final_df['rank_o'] = (
    final_df.groupby('ranking_id')['rating_o']
    .rank(ascending=False, method='min')
    .astype(int)
)
final_df['rank_d'] = (
    final_df.groupby('ranking_id')['rating_d']
    .rank(ascending=False, method='min')
    .astype(int)
)

final_df.to_csv('zidane_ratings_final.csv.gz', index=False, compression='gzip')
print("zidane_ratings_final.csv.gz saved!")
print(f"\nTotal rows in final output: {len(final_df)}")

print(f"\nMost recent ZIDANE ratings (top 20):")
print(final_df[final_df['most_recent'] == 1][
    ['rank', 'team', 'league', 'rating', 'games_played', 'last_match_date', 'last_match']
].head(20).to_string(index=False))

# ============================================================
# SEASON-END TOP 5 REPORT
# ============================================================
# Last snapshot of each season - good for spot-checking responsiveness

print(f"\n{'='*65}")
print("ZIDANE - Top 5 at end of each season")
print(f"{'='*65}")

season_end_ids = final_df.groupby('season')['ranking_id'].max()

for season, snap_id in season_end_ids.items():
    snap = final_df[final_df['ranking_id'] == snap_id].copy()
    snap_date = snap['date'].iloc[0]
    print(f"\n  {season}  (snapshot: {snap_date})")
    print(f"  {'Rank':<6} {'Team':<35} {'League':<12} {'Rating':>8}")
    print(f"  {'-'*63}")
    for _, row in snap.head(5).iterrows():
        print(f"  {int(row['rank']):<6} {row['team']:<35} {row['league']:<12} {row['rating']:>8.3f}")
