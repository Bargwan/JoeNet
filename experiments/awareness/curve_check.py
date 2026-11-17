"""
Is p_win low because of round length (the turns-left table) or because of how the
chance of completing within k turns is worked out? At each prediction (seat 0's
pickup decisions, not down, objective not held) record the curve P_k (chance of
holding the objective within k turns, this turn counted as 1) and P(k); then for
every k up to the turns seat 0 actually got this round, compare P_k with whether it
held the objective by then. Also compares the turns-left table with the turns got.

Usage: PYTHONPATH=. python curve_check.py N FIRST
"""
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

import agents as agents_mod
from agents import HeuristicAgent, ProbabilisticAgent
from engine import JoeEngine
from game_context import GameContext
from melds import find_melds
from player_view import PlayerView

LAST = {}
_Avail = agents_mod.Availability


class Recording(_Avail):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        LAST['model'] = self


agents_mod.Availability = Recording


def curve_for(helper, view):
    hand = view.me.private_hand
    rs, rr = view.objective
    helper._facts = None
    p, _ = helper._find_best_seed_allocation(hand, rs, rr, view, 0, extra_turns=1)
    m = LAST['model']   # the last model built: the real hand's (masks are built first)
    curve = m.sets_chance(hand, rs) * m.runs_chance(hand, rr)
    # the plan's card-budget cut: smallest needed count reproducing p
    for need in range(0, 20):
        c = np.where(m.card_budget >= need, curve, 0.0)
        if abs(float(m.p_turns @ c) - p) < 1e-9:
            return p, c, m.p_turns
    return p, curve, m.p_turns


def play(seed):
    ags = [ProbabilisticAgent(random_seed=101)] + [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(1, 4)]
    helper = ProbabilisticAgent(random_seed=0)
    ctx = GameContext(num_players=4, seed=seed)
    eng = JoeEngine(ctx)
    eng.advance()
    preds, rnd, out = [], None, []

    def close():
        for pr in preds:
            out.append((pr['p'], pr['curve'], pr['pt'], pr['turns'], pr['done_at'], pr['round']))

    while (d := eng.decider()) is not None:
        st, i = d
        if ctx.current_round_idx != rnd:
            close()
            preds, rnd = [], ctx.current_round_idx
        view = PlayerView(ctx, i)
        if i == 0 and st == 'pickup_decision':
            for pr in preds:
                pr['turns'] += 1
            if not view.me.is_down and find_melds(view.me.private_hand, *view.objective) is None:
                p, c, pt = curve_for(helper, view)
                preds.append({'p': p, 'curve': c, 'pt': pt, 'turns': 1, 'done_at': None, 'round': rnd})
        eng.apply(ags[i].select_action(st, view, ctx.legal_actions(i, st)))
        if ctx.current_round_idx == rnd and (ctx.players[0].is_down or
                                             find_melds(ctx.players[0].private_hand, *ctx.config.objective_map[rnd]) is not None):
            for pr in preds:
                if pr['done_at'] is None:
                    pr['done_at'] = pr['turns']
    close()
    return out


if __name__ == '__main__':
    n, first = int(sys.argv[1]), int(sys.argv[2])
    with Pool(15) as pool:
        rows = [r for g in pool.map(play, range(first, first + n)) for r in g]
    import json, os
    if os.environ.get('SAVE'):
        json.dump([(p, list(map(float, c)), list(map(float, pt)), t, d, r) for p, c, pt, t, d, r in rows], open(os.environ['SAVE'], 'w'))
    K = 16
    # Kaplan-Meier: completion is the event; a round that ended first (by anyone) censors it
    at_risk, surv, km = len(rows), 1.0, [0.0]
    for k in range(1, K):
        events = sum(1 for r in rows if r[4] == k)
        censored = sum(1 for r in rows if r[4] is None and r[3] == k)
        if at_risk:
            surv *= 1 - events / at_risk
        km.append(1 - surv)
        at_risk -= events + censored
    model = [np.mean([r[1][min(k, len(r[1]) - 1)] for r in rows]) for k in range(K)]
    print('Kaplan-Meier, chance of holding the objective within k turns (all predictions): model vs actual')
    for k in range(1, K):
        print(f'  k={k:2d}  model {model[k]:.3f}  actual {km[k]:.3f}')
    pred_k, act_k, n_k = np.zeros(K), np.zeros(K), np.zeros(K)
    for p, c, pt, turns, done, rd in rows:
        for k in range(1, min(turns, K - 1) + 1):
            pred_k[k] += c[min(k, len(c) - 1)]
            act_k[k] += done is not None and done <= k
            n_k[k] += 1
    print(f'{len(rows)} predictions; mean p_win {np.mean([r[0] for r in rows]):.3f}, completed {np.mean([r[4] is not None for r in rows]):.3f}')
    print('Within k turns (this turn = 1), over predictions that got at least k turns: predicted P_k vs actual')
    for k in range(1, K):
        if n_k[k]:
            print(f'  k={k:2d}  n {int(n_k[k]):6d}  predicted {pred_k[k] / n_k[k]:.3f}  actual {act_k[k] / n_k[k]:.3f}')
    # Round length: predicted mean turns vs turns got (censored by seat 0 ending it is ignored here)
    mean_pred_turns = np.mean([float(np.arange(len(pt)) @ pt) for _, _, pt, *_ in rows])
    print(f'Turns: predicted mean {mean_pred_turns:.2f}, actually got {np.mean([r[3] for r in rows]):.2f}')
    # p_win with the true turns: P_k at the turns seat 0 actually got
    pk_true = np.mean([c[min(turns, len(c) - 1)] for _, c, _, turns, _, _ in rows])
    print(f'p_win with the true number of turns: {pk_true:.3f} (table: {np.mean([r[0] for r in rows]):.3f})')
