"""Rivalries tab (docs/data/rivalries/): every pair of franchises that has met.
Shared module for the daily-matchup sites (WNBA, NHL, MLB here; same as
DUNCAN's NBA version plus ties and per-sport settings). Same files and fields
as DILLON/DUNCAN, so the page code is shared in shape.

index.json           the current season's table (through the latest games),
                     plus the list of seasons with a snapshot.
seasons/<S>.json     the table as of the end of season S (completed seasons;
                     frozen once the season is over).
scores.json          each pair's [Rivalry Score, rank] by season.
pairs/<A>__<B>.json  every meeting, chronological, with both teams' ratings
                     going in and that game's Quality / Stakes / Juice; playoff
                     games carry their round. Only changes when the pair plays.

Teams are DUNCAN's canonical franchises: a rename stays one team (Bullets ->
Wizards, all three Nets cities), a relocation starts a new one (SuperSonics vs
Thunder). Records cover every game from 1977 (the 1976-77 season); the Daily
Matchups metrics start in March 1977.

What differs from the NFL: playoff meetings count by SERIES, not by game (a
seven-game series is one playoff meeting, weighted by its round), and the
per-game weights are halved because NBA pairs meet 2-4 times a regular
season, about double the NFL's division rivals.

Ratings, as of season S, each put on 0-100 among the pairs active in the last
30 seasons (weakest 0, median 50, strongest 100, linear between):
  Zeitgeist  recent seasons: each season's meeting events (one for the regular season, one per postseason
             matchup, one for a conference championship) at their weight, with their Juice, fading by half
             every Z_HALF_LIFE seasons (see the fleet ruleset below).
  Legacy     the whole series: 2 ln(1 + the sum of its events' weight x Quality / 50).
  Rivalry Score  BLEND_Z * Zeitgeist + (1 - BLEND_Z) * Legacy, rescaled the same way.
Quality / Stakes / Juice averages use 30-season linear weights blended with
SHRINK_K average games; the 80+ columns count window games at 80 or more.
"""
import json
import math
import os
import re

import pandas as pd

WINDOW = 30
SHRINK_K = 10
HIGH = 80
Z_HALF_LIFE = 2
Z_FLOOR = 0.01
Z_PLAYOFF, Z_BIG, Z_JUICE_SERIES = 2, 4, 2
BLEND_Z = 0.65
# Per sport. Per-game regular-season weights scale with how often division
# rivals meet (NFL 2/season = 0.25 base, 2 Juice), so a season of division
# games weighs about the same in every league.
SPORTS = {
    'WNBA': {'csv': 'all_wnba_games.csv', 'base': 0.125, 'juice': 1.0, 'close': 3,
             'big': ('Semi', 'Final'), 'final': 'Final', 'round_src': 'odds'},
    'NHL':  {'csv': 'all_nhl_games.csv', 'base': 0.125, 'juice': 1.0, 'close': 1,
             'big': ('Conf Final', 'Final'), 'final': 'Final', 'round_src': 'odds'},
    'MLB':  {'csv': 'all_mlb_games.csv', 'base': 0.04, 'juice': 0.3, 'close': 1,
             'big': ('LCS', 'WS'), 'final': 'WS', 'round_src': 'gametype'},
    'MLS':  {'csv': 'all_club_games.csv', 'base': 0.2, 'juice': 1.6, 'close': 1,
             'big': ('Conf Final', 'Final'), 'final': 'Final', 'round_src': 'soccer'},
    # Euro club soccer: league pairs meet twice a season (like NFL division rivals).
    # 'big' / 'final' are filled in by _euro_games (round names carry the competition).
    'EURO': {'base': 0.25, 'juice': 2.0, 'close': 1, 'big': (), 'final': 'Champions League Final', 'round_src': 'soccer'},
}
STAGE_ROUND = {'wild-card': 'Wild Card', 'round-one': 'R1', 'semifinals': 'R2', 'final': 'Conf Final'}
GAMETYPE_ROUND = {'wildcard': 'WC', 'divisionseries': 'DS', 'lcs': 'LCS', 'worldseries': 'WS'}
OUT = 'docs/data/rivalries'
MIN_MEETINGS = {'EURO': 10}   # meetings in the 30-season window to be ranked that season




def _write_if_changed(path, obj):
    s = json.dumps(obj, separators=(',', ':'))
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == s:
                return False
    with open(path, 'w') as f:
        f.write(s)
    return True


def _rec(w, l):
    return f"{w}-{l}"


def _rounds(season):
    """(team, opp) -> round code for the season's playoff series, from the
    playoff_odds file written earlier in the same run."""
    path = f'docs/data/playoff_odds/{season}.json'
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        d = json.load(f)
    if not d.get('snapshots'):
        return out
    for t in d['snapshots'][-1]['teams']:
        for x in t.get('series', []):
            out[(t['team'], x['opp'])] = x['round']
    return out


def build(dm_all, display_name, slug_fn, sport, games=None, clubs=None, log=print):
    """dm_all: Daily Matchups seasons (canonical team names; stakes keyed home/away).
    slug_fn: the site's generate_data.slug, so pair files match team-page slugs."""
    global _slug, CFG, SPORT
    _slug = slug_fn
    CFG = SPORTS[sport]
    SPORT = sport
    if sport == 'EURO':
        g = _euro_games(games, clubs)
        dm_all = {int(str(k)[:4]): v for k, v in dm_all.items()}   # '2025-26' -> 2025
    elif sport == 'MLS':
        g = _soccer_games(games)
    else:
        g = pd.read_csv(CFG['csv'], low_memory=False)
    g['season'] = g['season'].astype(int)
    if 'gametype' in g.columns:
        g = g[g['gametype'].isin(['regular', 'playoff'] + list(GAMETYPE_ROUND))]
    cur = int(g['season'].max())
    first_season = int(g['season'].min())

    metrics, playoff_days = {}, set()
    for season, days in dm_all.items():
        for day in days:
            if day.get('playoffs'):
                playoff_days.add(day['date'])
            for m in day['games']:
                metrics[(day['date'], frozenset((m['home'], m['away'])))] = m
    rounds = {}

    meetings = {}
    for r in g.itertuples(index=False):
        home, away = r.home_team_name, r.visitor_team_name
        if pd.isna(r.home_pts) or pd.isna(r.visitor_pts):
            continue
        a, b = sorted((home, away))
        date = str(r.date_game)[:10]
        m = metrics.get((date, frozenset((home, away))))
        rnd = None
        if CFG['round_src'] == 'soccer':
            rnd = r.round if isinstance(getattr(r, 'round', None), str) else None
        elif CFG['round_src'] == 'gametype':
            rnd = GAMETYPE_ROUND.get(getattr(r, 'gametype', ''))
        elif date in playoff_days or int(getattr(r, 'is_playoff_game_flag', 0) or 0):
            if r.season not in rounds:
                rounds[r.season] = _rounds(int(r.season))
            rnd = rounds[r.season].get((home, away)) or rounds[r.season].get((away, home)) or 'R1'
        row = {
            'season': int(r.season), 'date': date, 'home': home, 'away': away,
            'home_name': display_name(home, r.season), 'away_name': display_name(away, r.season),
            'neutral': bool(int(getattr(r, 'is_neutral', 0) or 0)), 'home_pts': int(r.home_pts), 'away_pts': int(r.visitor_pts),
        }
        if rnd:
            row['round'] = rnd
            if isinstance(getattr(r, 'comp', None), str):
                row['comp'] = r.comp
            if isinstance(getattr(r, 'series_winner', None), str):
                row['series_winner'] = r.series_winner
        if isinstance(getattr(r, 'pens_winner', None), str):   # NaN when no shootout: never write it
            row['pens_winner'] = r.pens_winner
        if isinstance(getattr(r, 'comp', None), str):
            row['comp'] = r.comp
        if int(getattr(r, 'is_cup_final', 0) or 0):
            row['cup_final'] = True
        if m is not None:
            row.update({
                'kickoff': m.get('kickoff'),
                'home_rank': m.get('home_rank'), 'away_rank': m.get('away_rank'),
                'home_record': m.get('home_record'), 'away_record': m.get('away_record'),
                'p_home': m.get('p_home'), 'p_away': m.get('p_away'), 'p_draw': m.get('p_draw'),
                'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
                'odds': m.get('stakes'),
            })
        if SPORT == 'EURO':
            if row['home_name'] == home and row['away_name'] == away:
                del row['home_name'], row['away_name']
            if row.get('odds'):
                row['odds'] = {side: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()} if isinstance(o, dict) else o
                               for side, o in row['odds'].items()}
        meetings.setdefault((a, b), []).append(row)
    for ms in meetings.values():
        ms.sort(key=lambda x: (x['date'], x['home']))

    upcoming = {}
    for (date, pair), m in metrics.items():
        if m.get('result') or len(pair) != 2:
            continue
        a, b = sorted(pair)
        if (a, b) in upcoming and upcoming[(a, b)]['date'] <= date:
            continue
        season = max(dm_all)
        upcoming[(a, b)] = {
            'season': season, 'date': date, 'kickoff': m.get('kickoff'), 'home': m['home'], 'away': m['away'],
            'home_name': display_name(m['home'], season), 'away_name': display_name(m['away'], season),
            'neutral': bool(m.get('neutral')), 'p_home': m.get('p_home'), 'p_away': m.get('p_away'), 'p_draw': m.get('p_draw'), 'line': m.get('line'),
            'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
            'odds': m.get('stakes'),
        }

    os.makedirs(f'{OUT}/pairs', exist_ok=True)
    os.makedirs(f'{OUT}/seasons', exist_ok=True)
    changed = 0
    written = set()
    for (a, b), ms in meetings.items():
        written.add(f"{_slug(a)}__{_slug(b)}.json")
        changed += _write_if_changed(f"{OUT}/pairs/{_slug(a)}__{_slug(b)}.json", {
            'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}", 'first': ms[0]['season'],
            'meetings': ms, 'upcoming': upcoming.get((a, b)),
        })

    for f in os.listdir(f'{OUT}/pairs'):       # pair files from an older naming, or pairs no longer present
        if f.endswith('.json') and f not in written:
            os.remove(f'{OUT}/pairs/{f}')
            changed += 1
    scores, seasons, prev_rank, current = {}, [], {}, None
    for S in range(first_season, cur + 1):
        rows = _season_table(meetings, S, display_name, first_season)
        if not rows:
            continue
        for r in rows:
            r['prev_rank'] = prev_rank.get(r['slug'])
            if r.get('score') is not None:
                scores.setdefault(r['slug'], {})[str(S)] = [r['score'], r['rank']]
        prev_rank = {r['slug']: r['rank'] for r in rows if r.get('rank') is not None}
        if SPORT == 'EURO':   # thousands of pairs: season tables carry only the ranked ones
            rows = [r for r in rows if r.get('rank') is not None]
            for r in rows:
                if r.get('current_names') == [r['a'], r['b']]:
                    del r['current_names']
        doc = {'season': S, 'complete': S < cur, 'window': [max(S - WINDOW + 1, first_season), S], 'pairs': rows}
        seasons.append(S)
        if S < cur:
            changed += _write_if_changed(f'{OUT}/seasons/{S}.json', doc)
        else:
            current = doc
    for (a, b), up in upcoming.items():
        for r in current['pairs']:
            if r['a'] == a and r['b'] == b:
                r['next'] = {k: up[k] for k in ('season', 'date', 'kickoff')}
    current.update({'seasons': sorted(seasons, reverse=True), 'current_season': cur, 'window_seasons': WINDOW,
                    'shrink_k': SHRINK_K, 'high': HIGH, 'metrics_from': min(int(s) for s in dm_all) if dm_all else None})
    changed += _write_if_changed(f'{OUT}/index.json', current)
    changed += _write_if_changed(f'{OUT}/scores.json', scores)
    log(f"  {len(meetings)} rivalries, {len(seasons)} seasons, {changed} file(s) changed")
    return current


def _series(ms):
    """Playoff games grouped into series: (season, round) -> games."""
    out = {}
    for x in ms:
        if x.get('round'):
            out.setdefault((x['season'], x['round']), []).append(x)
    return out


# ── Fleet ruleset (Ronjan, 12/2026; research: power-rankings-research/rivalry-canvass-2026-12) ───────────
# The same rules on every site. A pair's regular-season meetings in a season are one event (its best game);
# each postseason matchup (a series or a single game) is one event at its round's weight; a conference
# championship is its own event at regular-season weight. Weights: 1 regular season, 3 playoff round,
# TITLE_W national semifinal or final. An event's Legacy value is its weight x its best game's Quality / 50
# (no Quality yet = 50); its Zeitgeist value is its weight x (F_BASE + F_JUICE x the best game's high-Juice
# share). Legacy = 2 ln(1 + the sum of the pair's event values through S); Zeitgeist = the event values
# fading by half every Z_HALF_LIFE seasons. No balance factor: Quality already says how competitive the
# games were.
TITLE_W = 8
F_BASE, F_JUICE = 0.125, 1.0


def _fleet_scores(ms, S):
    """(Legacy raw, Zeitgeist raw) for one pair's meetings through season S."""
    by = {}
    for x in ms:
        by.setdefault(x['season'], []).append(x)
    leg = zt = 0.0
    for season, xs in by.items():
        ev = {}
        for x in xs:
            w, k = _level(x)
            ev.setdefault(k, (w, []))[1].append(x)
        leg += sum(w * max(((x['quality'] if x.get('quality') is not None else 50) / 50) for x in g) for w, g in ev.values())
        d = 0.5 ** ((S - season) / Z_HALF_LIFE)
        if d >= Z_FLOOR:
            zt += d * sum(w * max(F_BASE + F_JUICE * (max(0.0, (x['juice'] - 50) / 50) if x.get('juice') is not None else 0.0) for x in g)
                          for w, g in ev.values())
    return 2 * math.log1p(leg), zt


def _level(x):
    """(weight, event): league matches are the regular season; cup and European knockout rounds 3 (a
    two-legged tie is one event); Champions League semifinals and finals, Europa League finals and domestic
    cup finals TITLE_W."""
    rd = x.get('round')
    if not rd:
        return 1, 'reg'
    title = ('Quarterfinal' not in rd) and ((rd.startswith('Champions League') and (rd.endswith('Semifinal') or rd.endswith(' Final')))
                                            or rd.endswith(' Final'))
    return (TITLE_W if title else 3), ('ko', rd, x.get('comp'))


def _season_table(meetings, S, display_name, first_season):
    lo = S - WINDOW + 1
    pool = {k: [] for k in ('quality', 'stakes', 'juice')}
    rows = []
    for (a, b), all_ms in meetings.items():
        ms = [x for x in all_ms if x['season'] <= S]
        if not ms:
            continue
        r = _summarize(a, b, ms)
        r['current_names'] = [display_name(a, S), display_name(b, S)]
        G = 0.0
        wsum = {k: 0.0 for k in pool}
        wtot = {k: 0.0 for k in pool}
        high = {k: 0 for k in pool}
        for x in ms:
            if x['season'] < lo:
                continue
            w = (x['season'] - lo + 1) / WINDOW
            G += w
            for k in pool:
                v = x.get(k)
                if v is not None:
                    wsum[k] += w * v
                    wtot[k] += w
                    high[k] += v >= HIGH
                    pool[k].append((w, v))
        n_win = sum(1 for x in ms if x['season'] >= lo)
        if SPORT == 'EURO':   # the landing page's league filter: leagues they met in, this window
            r['leagues'] = sorted({x['comp'] for x in ms if x['season'] >= lo and x.get('comp') in LEAGUES})
        r['active'] = n_win >= MIN_MEETINGS.get(SPORT, 1)
        sr = _series(ms)
        big = sum(1 for (s, rd) in sr if rd in CFG['big'])
        r['_leg'], r['_zeit'] = _fleet_scores(ms, S)   # the fleet ruleset (below)
        r['_w'] = (wsum, wtot)
        for k in pool:
            r[f'{k}_high'] = high[k]
        rows.append(r)

    mean = {k: (sum(w * v for w, v in pool[k]) / sum(w for w, _ in pool[k]) if pool[k] else 50.0) for k in pool}

    def stretch(vals):
        v = sorted(vals.values())
        if not v:
            return {}
        n = len(v)
        med = (v[(n - 1) // 2] + v[n // 2]) / 2
        return {k: (50 + 50 * (x - med) / ((v[-1] - med) or 1) if x >= med else 50 * (x - v[0]) / ((med - v[0]) or 1))
                for k, x in vals.items()}

    act = [r for r in rows if r['active']]
    z = stretch({r['slug']: r['_zeit'] for r in act})
    lg = stretch({r['slug']: r['_leg'] for r in act})
    blend = stretch({k: BLEND_Z * z[k] + (1 - BLEND_Z) * lg[k] for k in z})
    for r in rows:
        wsum, wtot = r.pop('_w')
        for k in pool:
            r[f'{k}_adj'] = round((wsum[k] + SHRINK_K * mean[k]) / (wtot[k] + SHRINK_K), 1) if r['active'] else None
        r.pop('_zeit'); r.pop('_leg')
        if r['slug'] in blend:
            r['score'] = int(round(blend[r['slug']]))
            r['zeitgeist'] = int(round(z[r['slug']]))
            r['legacy'] = int(round(lg[r['slug']]))
            r['raw'] = blend[r['slug']]
        else:
            r['score'] = r['zeitgeist'] = r['legacy'] = None
    ranked = sorted((r for r in rows if r['score'] is not None), key=lambda r: (-r['raw'], r['slug']))
    for i, r in enumerate(ranked, 1):
        r['rank'] = i
    for r in rows:
        r.setdefault('rank', None)
        r.pop('raw', None)
    rows.sort(key=lambda r: (r['rank'] is None, r['rank'] or 0, r['slug']))
    return rows


def _summarize(a, b, ms):
    def tally(rows):
        aw = bw = t = 0
        for x in rows:
            ap = x['home_pts'] if x['home'] == a else x['away_pts']
            bp = x['home_pts'] if x['home'] == b else x['away_pts']
            aw += ap > bp; bw += bp > ap; t += ap == bp
        return aw, bw, t

    aw, bw, ties = tally(ms)
    sr = _series(ms)
    ps_w = ps_l = f_w = f_l = 0
    for (s, rd), games in sr.items():
        x, y, _ = tally(games)
        won = (games[-1].get('series_winner') == a) if games[-1].get('series_winner') else x > y
        ps_w += won; ps_l += not won
        if rd == CFG['final']:
            f_w += won; f_l += not won
    n = len(ms)
    streak_team, streak = None, 0
    for x in reversed(ms):
        if x['home_pts'] == x['away_pts']:
            break
        w = x['home'] if x['home_pts'] > x['away_pts'] else x['away']
        if streak_team in (None, w):
            streak_team, streak = w, streak + 1
        else:
            break
    last = ms[-1]
    return {
        'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}",
        'games': n, 'record': _rec(aw, bw) + (f'-{ties}' if ties else ''), 'a_w': aw, 'b_w': bw, 'ties': ties,
        'ps_games': len(sr), 'ps_record': _rec(ps_w, ps_l), 'sb_games': f_w + f_l, 'sb_record': _rec(f_w, f_l),   # sb_* = the league's final round (field names shared with DILLON)
        'first': ms[0]['season'], 'last': last['season'],
        'one_score': round(sum(abs(x['home_pts'] - x['away_pts']) <= CFG['close'] for x in ms) / n, 3),
        'balance': round(1 - abs(aw - bw) / n, 3),
        'streak': {'team': streak_team, 'n': streak},
        'last_meeting': {k: last.get(k) for k in ('season', 'date', 'home', 'away', 'home_pts', 'away_pts', 'neutral', 'round', 'comp')},
    }




def _soccer_games(lg):
    """COBI's own MLS game list (generate_data's games_lg, canonical names and
    its is_playoff rule: ESPN stage when staged, else after Decision Day) in
    the shared shape. Duplicate rows (same date, teams and score) count once.
    Playoff matches carry their round and the series winner (the side that
    played on, or the MLS Cup winner, on penalties if needed); a shootout's
    winner rides along, though the match counts as a draw."""
    g = lg[~lg['stage'].fillna('').str.startswith('mls-is-back')].copy()
    g['date_game'] = g['date'].dt.strftime('%Y-%m-%d')
    g['season'] = g['date'].dt.year.astype(int)
    g = g.drop_duplicates(subset=['date_game', 'home_team', 'away_team', 'home_score', 'away_score'])
    g = g.rename(columns={'home_team': 'home_team_name', 'away_team': 'visitor_team_name',
                          'home_score': 'home_pts', 'away_score': 'visitor_pts'})
    g['is_neutral'] = g['neutral'].astype(str).str.lower().isin(['true', '1']).astype(int)
    g['pens_winner'] = [w if str(p).lower() in ('true', '1') and isinstance(w, str) else None
                        for p, w in zip(g['penalties'], g['shootout_winner'])]
    g['po'] = g['is_playoff'].astype(bool)
    # Years without ESPN stage slugs: COBI's Decision Day heuristic misfiles
    # some final-weekend games (2010's last round was spread over days with
    # fewer than 6 games). Sturdier here: every club plays the same number of
    # regular-season games, and clubs that miss the playoffs play exactly that
    # many, so a match is a playoff match only when it's past BOTH clubs'
    # regular-season count.
    unstaged = g['stage'].fillna('').eq('').groupby(g['season']).transform('all') | g['stage'].isin(['Regular', 'Playoff', 'Final'])
    for season, sg in g[unstaged].groupby('season'):
        sg = sg.sort_values('date_game')
        counts = {}
        for t in set(sg['home_team_name']) | set(sg['visitor_team_name']):
            counts[t] = int(((sg['home_team_name'] == t) | (sg['visitor_team_name'] == t)).sum())
        n_rs = min(counts.values())
        seen = {}
        for i, r in sg.iterrows():
            h, v = r['home_team_name'], r['visitor_team_name']
            seen[h] = seen.get(h, 0) + 1; seen[v] = seen.get(v, 0) + 1
            g.at[i, 'po'] = seen[h] > n_rs and seen[v] > n_rs
    g['round'] = None
    g['series_winner'] = None
    for season, sg in g[g['po']].groupby('season'):
        sg = sg.sort_values('date_game')
        last_date = sg['date_game'].max()
        series = {}
        for i, r in sg.iterrows():
            series.setdefault(frozenset((r['home_team_name'], r['visitor_team_name'])), []).append(i)
        order = sorted(series, key=lambda k: g.loc[series[k][-1], 'date_game'])
        final = [k for k in order if g.loc[series[k][-1], 'date_game'] == last_date][-1:]
        conf = [k for k in order if k not in final][-2:]
        for k, idxs in series.items():
            st = str(g.loc[idxs[0], 'stage'] or '').lower()
            if k in final or st in ('final', 'mls-cup'):
                rd = 'Final'
            elif any(t in st for t in STAGE_ROUND) and 'playoffs---' in st:
                rd = STAGE_ROUND.get(st.split('playoffs---')[-1], 'R1')
            elif k in conf:
                rd = 'Conf Final'
            else:
                rd = 'R1'
            last = g.loc[idxs[-1]]
            if rd == 'Final' or k == order[-1]:
                hp, ap = last['home_pts'], last['visitor_pts']
                w = last['home_team_name'] if hp > ap else last['visitor_team_name'] if ap > hp else last['pens_winner']
            else:
                later = sg[sg['date_game'] > last['date_game']]
                played_on = [t for t in k if ((later['home_team_name'] == t) | (later['visitor_team_name'] == t)).any()]
                w = played_on[0] if len(played_on) == 1 else None
            for i in idxs:
                g.at[i, 'round'] = rd
                g.at[i, 'series_winner'] = w
    return g


# ── Euro club soccer (ZIDANE) ────────────────────────────────────────────────
EURO_COMPS = ('Champions League', 'Europa League', 'Conference League')
CUPS = ('FA Cup', 'Copa del Rey', 'DFB-Pokal', 'Coppa Italia')
LEAGUES = ('EPL', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1')
DEPTH_NAME = {0: 'Final', 1: 'Semifinal', 2: 'Quarterfinal', 3: 'Round of 16'}
GROUP_WINDOW = 75    # days: group-stage triangles; knockout rematches are further apart
TIE_GAP = 45         # days: legs and replays of one tie


def _euro_games(games, clubs):
    """games: generate_data's games_raw (played matches; 'season' label per
    match, comp_season for cups and Europe). clubs: the clubs with team pages
    (Big 5); only matches between two of them are kept.

    Knockout detection, by structure: a European match is a group/league-stage
    match when both clubs also played a common third club in that competition
    within GROUP_WINDOW days (a group is a round robin). From 2024-25 the
    league phase (no groups) runs to the end of January; matches before it
    (qualifying) and after it are knockouts. Cup matches are all knockouts.
    A tie = a pair's knockout matches in one competition season within TIE_GAP
    days of each other (two legs, replays). Winner = the club that played on in
    that competition; in a final, aggregate goals, then the shootout. Rounds
    are named back from the final: Final, Semifinal, Quarterfinal, Round of 16,
    then Earlier round (ongoing competitions: Knockout round)."""
    lg = games.copy()
    lg['date'] = pd.to_datetime(lg['date'])
    lg['label'] = lg['comp_season'].where(lg['comp_season'].notna(), lg['season']).astype(str)
    lg['season'] = lg['label'].str[:4].astype(int)
    lg = lg[lg['home_team'].isin(clubs) & lg['away_team'].isin(clubs)].copy()
    full = games.copy(); full['date'] = pd.to_datetime(full['date'])
    full['label'] = full['comp_season'].where(full['comp_season'].notna(), full['season']).astype(str)
    cur_label = full['label'].max()
    lg = lg.drop_duplicates(subset=['date', 'home_team', 'away_team', 'home_score', 'away_score', 'competition'])
    lg['round'] = None
    lg['series_winner'] = None
    lg['round'] = lg['round'].astype(object); lg['series_winner'] = lg['series_winner'].astype(object)
    where = {(d, h, a, c): i for i, d, h, a, c in zip(lg.index, lg['date'], lg['home_team'], lg['away_team'], lg['competition'])}
    clubs = set(clubs)
    # Knockout structure from EVERY club (a Big-5 club's earlier opponents may not be Big 5).
    for (comp, label), cg in full[full['competition'].isin(EURO_COMPS + CUPS)].groupby(['competition', 'label']):
        cg = cg.sort_values('date')
        year = int(label[:4])
        ko = pd.Series(True, index=cg.index)
        if comp in EURO_COMPS:
            if year >= 2024:
                per_day = cg.groupby(cg['date'].dt.normalize()).size()
                days = per_day[(per_day.index >= pd.Timestamp(year, 9, 1)) & (per_day >= 6)].index
                start = days.min() if len(days) else pd.Timestamp(year, 9, 15)
                ko = (cg['date'] < start) | (cg['date'] >= pd.Timestamp(year + 1, 2, 1))
            else:
                opp = {}
                for d, h, a in zip(cg['date'], cg['home_team'], cg['away_team']):
                    opp.setdefault(h, []).append((a, d)); opp.setdefault(a, []).append((h, d))
                for i, d, h, a in zip(cg.index, cg['date'], cg['home_team'], cg['away_team']):
                    near = lambda t: {o for o, dd in opp[t] if abs((dd - d).days) <= GROUP_WINDOW and o not in (h, a)}
                    if near(h) & near(a):
                        ko[i] = False
        k = cg[ko]
        if k.empty:
            continue
        # ties
        ties = []
        for pair, pg in k.groupby(k.apply(lambda r: tuple(sorted((r['home_team'], r['away_team']))), axis=1)):
            run = []
            for i, d in zip(pg.index, pg['date']):
                if run and (d - k.at[run[-1], 'date']).days > TIE_GAP:
                    ties.append((pair, run)); run = []
                run.append(i)
            ties.append((pair, run))
        ties.sort(key=lambda t: k.at[t[1][0], 'date'])
        complete = label < cur_label
        def later(team, after):
            return ((k['date'] > after) & ((k['home_team'] == team) | (k['away_team'] == team))).any()
        win = {}
        for n, (pair, idx) in enumerate(ties):
            end = k.at[idx[-1], 'date']
            on = [t for t in pair if later(t, end)]
            if len(on) == 1:
                win[n] = on[0]
            elif not on and complete:   # the final (or a tie nobody played on from)
                gf = {t: 0 for t in pair}
                for i in idx:
                    gf[k.at[i, 'home_team']] += k.at[i, 'home_score']; gf[k.at[i, 'away_team']] += k.at[i, 'away_score']
                sw = k.at[idx[-1], 'shootout_winner']
                if gf[pair[0]] != gf[pair[1]]:
                    win[n] = max(pair, key=gf.get)
                elif isinstance(sw, str):
                    win[n] = sw
        # depth back from the final (completed competitions only)
        final_n = len(ties) - 1 if complete and ties else None
        depth = {}
        if final_n is not None:
            depth[final_n] = 0
            frontier = [(final_n, 0)]
            while frontier:
                n, dpt = frontier.pop()
                for t in ties[n][0]:
                    prev = [m for m in range(n) if t in ties[m][0] and win.get(m) == t]
                    if prev:
                        m = max(prev, key=lambda m: k.at[ties[m][1][0], 'date'])
                        if m not in depth:
                            depth[m] = dpt + 1
                            frontier.append((m, dpt + 1))
        for n, (pair, idx) in enumerate(ties):
            if not set(pair) <= clubs:
                continue
            rnd = DEPTH_NAME.get(depth[n], 'Earlier round') if n in depth else ('Earlier round' if complete else 'Knockout round')
            name = f'{comp} {rnd}'
            for i in idx:
                j = where.get((k.at[i, 'date'], k.at[i, 'home_team'], k.at[i, 'away_team'], comp))
                if j is not None:
                    lg.at[j, 'round'] = name
                    lg.at[j, 'series_winner'] = win.get(n)
    big = {'Champions League Semifinal', 'Champions League Final', 'Europa League Final'} | {f'{c} Final' for c in CUPS}
    CFG['big'] = tuple(sorted(big))
    out = pd.DataFrame({
        'date_game': lg['date'].dt.strftime('%Y-%m-%d'), 'season': lg['season'],
        'home_team_name': lg['home_team'], 'visitor_team_name': lg['away_team'],
        'home_pts': lg['home_score'], 'visitor_pts': lg['away_score'],
        'is_neutral': lg['neutral'].fillna(False).astype(int),
        'pens_winner': lg['shootout_winner'].where(lg['shootout_winner'].apply(lambda v: isinstance(v, str))),
        'round': lg['round'], 'series_winner': lg['series_winner'], 'comp': lg['competition'],
    })
    return out
