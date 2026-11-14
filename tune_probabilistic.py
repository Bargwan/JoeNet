"""
Parameter sweep for ProbabilisticAgent, using matched deals.

Every setting plays the same seeded games (same first dealer and deals, see
GameContext) as ProbabilisticAgent in seat 0 against HeuristicAgents, so each
setting can be compared game by game with the default setting and with a
HeuristicAgent in seat 0. Pairing removes most of the luck of the deal.

Examples (4 players, 200 games per setting):
    # sweep the round-length estimate and the risk weight
    uv run python tune_probabilistic.py --horizon 7 10.9 15 --risk 0.5 1 1.5
    # tune how cautious the expected-value formula is
    uv run python tune_probabilistic.py --horizon 25 --threat-scale 0 0.5 1 \
        --survival-weight 0 0.5 1
    # compare the expected-value mode with objective-first mode
    uv run python tune_probabilistic.py --focus ev objective --pickup-ratio 1.05 1.2 \
        --may-i-ratio 1.2 2

Every value list is crossed with the others (the pickup and May-I ratios only
apply to objective-first mode). The default ProbabilisticAgent is always included.

Point differences are agent 0's final score minus the opponents' average:
lower is better (Joe scores penalty points).
"""
import argparse
import csv
import itertools
import math
import multiprocessing
import time

from tqdm import tqdm

from agents import HeuristicAgent, ProbabilisticAgent
from evaluate_arena import TournamentConfig, _worker_simulate_single_game

DEFAULTS = {'horizon': {3: 14.5, 4: 10.9}, 'risk': 1.0, 'min_horizon': 3,
            'pickup_ratio': 1.1, 'may_i_ratio': 1.5, 'threat_scale': 1.0, 'survival_weight': 1.0}
CONTROL = 'Heuristic (control)'


def _settings(players, args):
    """Every combination of the requested values, as (label, ProbabilisticAgent kwargs)."""
    horizon_arg = 'expected_horizon_3p' if players == 3 else 'expected_horizon_4p'
    horizons = args.horizon or [DEFAULTS['horizon'][players]]
    risks = args.risk or [DEFAULTS['risk']]
    floors = args.min_horizon or [DEFAULTS['min_horizon']]
    threats = args.threat_scale or [DEFAULTS['threat_scale']]
    survivals = args.survival_weight or [DEFAULTS['survival_weight']]
    tag_maths = bool(args.threat_scale or args.survival_weight)
    settings = {}
    for focus in args.focus:
        if focus == 'ev':
            ratios = [(None, None)]
        else:
            ratios = itertools.product(args.pickup_ratio or [DEFAULTS['pickup_ratio']],
                                       args.may_i_ratio or [DEFAULTS['may_i_ratio']])
        for horizon, risk, floor, threat, survival, (pickup, may_i) in itertools.product(
                horizons, risks, floors, threats, survivals, list(ratios)):
            kwargs = {horizon_arg: horizon, 'risk_weight': risk, 'min_horizon': floor,
                      'threat_scale': threat, 'survival_weight': survival}
            label = f"{focus} horizon={horizon:g} min={floor:g} risk={risk:g}"
            if tag_maths:
                label += f" threat={threat:g} survival={survival:g}"
            if focus == 'objective':
                kwargs.update(objective_first=True, pickup_ratio=pickup, may_i_ratio=may_i)
                label += f" pickup={pickup:g} may_i={may_i:g}"
            settings[label] = kwargs
    return settings


def _play(task):
    label, agents, seed = task
    result = _worker_simulate_single_game(
        TournamentConfig(name=label, agents=agents, num_games=1), seed=seed)
    return label, seed, result


def _mean_ci(values):
    """Mean and 95% half-width (normal approximation)."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float('nan')
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, 1.96 * sd / math.sqrt(n)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--players', type=int, default=4, choices=[3, 4])
    parser.add_argument('--games', type=int, default=200, help='Games per setting.')
    parser.add_argument('--seed', type=int, default=1000,
                        help='First game seed; games use seed, seed+1, ...')
    parser.add_argument('--horizon', type=float, nargs='+',
                        help='Expected round length in circuits (for this player count).')
    parser.add_argument('--risk', type=float, nargs='+', help='risk_weight values.')
    parser.add_argument('--min-horizon', type=float, nargs='+', help='min_horizon values.')
    parser.add_argument('--threat-scale', type=float, nargs='+', help='threat_scale values.')
    parser.add_argument('--survival-weight', type=float, nargs='+',
                        help='survival_weight values.')
    parser.add_argument('--focus', nargs='+', choices=['ev', 'objective'], default=['ev'],
                        help='Expected-value mode and/or objective-first mode.')
    parser.add_argument('--pickup-ratio', type=float, nargs='+',
                        help='Objective-first: pickup_ratio values.')
    parser.add_argument('--may-i-ratio', type=float, nargs='+',
                        help='Objective-first: may_i_ratio values.')
    parser.add_argument('--compare-to', help='Also compare every setting, game by game, with '
                        'this setting label (e.g. "ev horizon=25 min=3 risk=1").')
    parser.add_argument('--out', help='Optional CSV file for the summary.')
    args = parser.parse_args()

    players = args.players
    seeds = range(args.seed, args.seed + args.games)
    baseline = (f"ev horizon={DEFAULTS['horizon'][players]:g} min={DEFAULTS['min_horizon']:g} "
                f"risk={DEFAULTS['risk']:g}")
    settings = {baseline: {}, **_settings(players, args)}

    opponents = [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(1, players)]
    runs = {CONTROL: [HeuristicAgent(random_seed=101)] + opponents}
    for label, kwargs in settings.items():
        runs[label] = [ProbabilisticAgent(random_seed=101, **kwargs)] + opponents

    if args.compare_to and args.compare_to not in runs:
        parser.error(f"--compare-to: no setting labelled '{args.compare_to}'. "
                     f"Labels: {', '.join(runs)}")
    tasks = [(label, agents, seed) for seed in seeds for label, agents in runs.items()]
    print(f"{players} players | {len(runs)} runs x {args.games} games = {len(tasks)} games "
          f"| seeds {args.seed}-{args.seed + args.games - 1}")

    start = time.time()
    results = {label: {} for label in runs}
    workers = max(1, multiprocessing.cpu_count() - 1)
    with multiprocessing.Pool(workers) as pool:
        for label, seed, result in tqdm(pool.imap_unordered(_play, tasks), total=len(tasks),
                                        unit='game', ncols=80):
            results[label][seed] = result

    rows = []
    for label, by_seed in results.items():
        diffs = [by_seed[s]['point_differentials'][0] for s in seeds]
        win = sum(by_seed[s]['tournament_wins'] for s in seeds) / len(seeds)
        round_win = sum(by_seed[s]['round_wins'] for s in seeds) / (7 * len(seeds))
        mean, ci = _mean_ci(diffs)
        vs_base = _mean_ci([diffs[i] - results[baseline][s]['point_differentials'][0]
                            for i, s in enumerate(seeds)])
        vs_ctrl = _mean_ci([diffs[i] - results[CONTROL][s]['point_differentials'][0]
                            for i, s in enumerate(seeds)])
        vs_ref = (_mean_ci([diffs[i] - results[args.compare_to][s]['point_differentials'][0]
                            for i, s in enumerate(seeds)]) if args.compare_to else None)
        rows.append({'setting': label, 'game_win': win, 'round_win': round_win,
                     'point_diff': mean, 'point_diff_ci': ci,
                     'vs_default': vs_base[0], 'vs_default_ci': vs_base[1],
                     'vs_heuristic': vs_ctrl[0], 'vs_heuristic_ci': vs_ctrl[1],
                     **({'vs_reference': vs_ref[0], 'vs_reference_ci': vs_ref[1]} if vs_ref
                        else {})})
    rows.sort(key=lambda r: r['point_diff'])

    print(f"\nEven game-win share: {100 / players:.0f}%. Point differences: lower is better.")
    print(f"{'setting':<52}{'game win':>9}{'round win':>10}{'point diff':>16}"
          f"{'vs default (matched)':>24}{'vs Heuristic (matched)':>26}")
    for r in rows:
        print(f"{r['setting']:<52}{100 * r['game_win']:>8.1f}%{100 * r['round_win']:>9.1f}%"
              f"{r['point_diff']:>9.1f} ±{r['point_diff_ci']:>5.1f}"
              f"{r['vs_default']:>16.1f} ±{r['vs_default_ci']:>5.1f}"
              f"{r['vs_heuristic']:>18.1f} ±{r['vs_heuristic_ci']:>5.1f}")
    if args.compare_to:
        print(f"\nGame by game against '{args.compare_to}' (lower is better):")
        for r in rows:
            print(f"{r['setting']:<52}{r['vs_reference']:>9.1f} ±{r['vs_reference_ci']:>5.1f}")
    print(f"\n{time.time() - start:.0f}s")

    if args.out:
        with open(args.out, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Summary written to {args.out}")


if __name__ == '__main__':
    main()
