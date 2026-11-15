"""
Fits the behaviour model (behaviour.py) to what HeuristicAgents actually do, and
writes behaviour_params.json.

Games are the usual match-up (a ProbabilisticAgent in seat 0 against
HeuristicAgents, 4 players); only the HeuristicAgents' choices are recorded, while
they are not down (a player who is down discards by other rules):
- discards: their hand (with the card drawn) and the card discarded. The card just
  taken from the discard pile is left out of the choice unless they hold two (people
  don't take a card and throw it straight back);
- takes: their hand and the top discard, when they may take it, and whether they did;
- May-Is: the same, when offered one.

Discards are fitted as a choice among the cards held (conditional logit), takes and
May-Is as logistic regressions, per kind of objective, by Newton's method (both are
convex). Part of the games is held out to report how well each model predicts.

Usage: python fit_behaviour.py [games] [first seed]
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from actions import CallMayI, Discard, PickDiscard
from agents import HeuristicAgent, ProbabilisticAgent
from behaviour import FEATURES, KINDS, PARAMS_FILE, link_counts, objective_kind, penalty_log
from config import JoeConfig
from engine import JoeEngine
from game_context import GameContext
from player_view import PlayerView

HELD_OUT = 0.25   # share of games used only to report how well the models predict


def play(seed):
    """Every recorded choice in one game: (kind, event, hand 4x13, card, outcome, extra)."""
    agents = [ProbabilisticAgent(random_seed=101)] + \
             [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(1, 4)]
    ctx = GameContext(num_players=4, seed=seed)
    engine = JoeEngine(ctx)
    engine.advance()
    records = []
    taken = {}   # player -> card taken from the discard pile this turn
    while (decision := engine.decider()) is not None:
        state_id, i = decision
        view = PlayerView(ctx, i)
        legal = ctx.legal_actions(i, state_id)
        action = agents[i].select_action(state_id, view, legal)
        me = ctx.players[i]
        if i != 0 and not view.me.is_down:
            kind = objective_kind(*view.objective)
            hand = me.private_hand[:, :13].astype(int).tolist()
            if state_id == 'pickup_decision':
                taken.pop(i, None)
                if PickDiscard() in legal:
                    top = ctx.discard_pile[-1]
                    card = (int(top.suit), int(top.rank) % 13)
                    took = action == PickDiscard()
                    records.append((kind, 'take', hand, card, took, None))
                    if took:
                        taken[i] = card
            elif state_id == 'may_i_decision' and CallMayI() in legal:
                top = ctx.discard_pile[-1]
                card = (int(top.suit), int(top.rank) % 13)
                records.append((kind, 'may_i', hand, card, action == CallMayI(), None))
            elif state_id == 'discard_phase' and isinstance(action, Discard):
                card = (int(action.suit), int(action.rank) % 13)
                records.append((kind, 'discard', hand, card, True, taken.pop(i, None)))
        engine.apply(action)
    return seed, records


# --- Fitting ---

def _discard_design(events, log_pen):
    """Padded arrays for a conditional logit: X (E, M, 5), offset (E, M), chosen (E)."""
    rows = []
    for hand, card, taken in events:
        h = np.array(hand, dtype=float)
        links = link_counts(h)
        links[0] = np.maximum(links[0] - 1.0, 0.0)
        options, offsets, chosen = [], [], None
        for s in range(4):
            for r in range(13):
                copies = h[s, r]
                if copies == 0 or (taken == (s, r) and copies == 1):
                    continue
                if (s, r) == card:
                    chosen = len(options)
                options.append([-links[0, s, r], -links[1, s, r], -links[2, s, r],
                                -links[3, s, r], log_pen[r]])
                offsets.append(np.log(copies))
        if chosen is not None and len(options) > 1:
            rows.append((options, offsets, chosen))
    m = max(len(o) for o, _, _ in rows)
    X = np.zeros((len(rows), m, 5))
    off = np.full((len(rows), m), -np.inf)
    chosen = np.zeros(len(rows), dtype=int)
    for e, (o, f, c) in enumerate(rows):
        X[e, :len(o)] = o
        off[e, :len(f)] = f
        chosen[e] = c
    return X, off, chosen


def _logit_loglik(theta, X, off, chosen):
    u = X @ theta + off
    u = u - u.max(axis=1, keepdims=True)
    logp = u - np.log(np.exp(u).sum(axis=1, keepdims=True))
    return logp[np.arange(len(chosen)), chosen], np.exp(logp)


def fit_discard(X, off, chosen, mask=None, ridge=1e-4):
    """Maximum likelihood theta (5) for the conditional logit; `mask` fixes some at 0."""
    k = X.shape[2]
    mask = np.ones(k, dtype=bool) if mask is None else np.asarray(mask)
    theta = np.zeros(k)
    for _ in range(50):
        _, p = _logit_loglik(theta, X, off, chosen)
        mean = np.einsum('em,emk->ek', p, X)
        grad = (X[np.arange(len(chosen)), chosen] - mean).sum(axis=0) - ridge * theta
        second = np.einsum('em,emk,eml->kl', p, X, X) - np.einsum('ek,el->kl', mean, mean)
        hess = -second - ridge * np.eye(k)
        idx = np.where(mask)[0]
        step = np.zeros(k)
        step[idx] = np.linalg.solve(hess[np.ix_(idx, idx)], -grad[idx])
        theta = theta + step
        if np.abs(step).max() < 1e-8:
            break
    return theta


def _take_design(events, low):
    X, y = [], []
    for hand, (s, r), took in events:
        links = link_counts(np.array(hand, dtype=float))
        X.append([1.0, *links[:, s, r], low[r]])
        y.append(float(took))
    return np.array(X), np.array(y)


def fit_take(X, y, ridge=1e-4):
    """Maximum likelihood logistic regression by Newton's method (IRLS)."""
    theta = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(X @ theta)))
        grad = X.T @ (y - p) - ridge * theta
        hess = -(X.T * (p * (1 - p))) @ X - ridge * np.eye(len(theta))
        step = np.linalg.solve(hess, -grad)
        theta = theta + step
        if np.abs(step).max() < 1e-8:
            break
    return theta


def _take_loglik(theta, X, y):
    p = np.clip(1.0 / (1.0 + np.exp(-(X @ theta))), 1e-12, 1 - 1e-12)
    return y * np.log(p) + (1 - y) * np.log(1 - p), p


def _auc(p, y):
    """The chance a random taken card was rated above a random declined one."""
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 80000
    with Pool() as pool:
        results = pool.map(play, range(first, first + games))
    test_seeds = set(range(first + int(games * (1 - HELD_OUT)), first + games))
    config = JoeConfig()
    log_pen = penalty_log(config)
    low = np.array([config.card_penalty(r) == config.points_two_to_seven for r in range(13)],
                   dtype=float)

    params = {'discard': {}, 'take': {}, 'may_i': {}}
    print(f'{games} games (seeds {first}-{first + games - 1}), '
          f'last {len(test_seeds)} held out for the scores below')
    for kind in KINDS:
        split = {'train': [], 'test': []}
        for seed, records in results:
            part = 'test' if seed in test_seeds else 'train'
            split[part] += [r for r in records if r[0] == kind]

        # Discards
        def discards(part):
            return _discard_design([(h, c, t) for _, e, h, c, _, t in split[part]
                                    if e == 'discard'], log_pen)
        train, test = discards('train'), discards('test')
        models = {
            'uniform': np.zeros(5),
            'penalty only': fit_discard(*train, mask=[0, 0, 0, 0, 1]),
            'links only': fit_discard(*train, mask=[1, 1, 1, 1, 0]),
            'links + penalty': fit_discard(*train),
        }
        print(f'\n[{kind}] discards: {len(train[2])} fitted, {len(test[2])} held out '
              f'(about {np.isfinite(test[1]).sum(axis=1).mean():.1f} choices each)')
        print(f'  {"model":16} log-lik/discard  top-1  ' + '  '.join(f'{f:>6}' for f in FEATURES)
              + '   gamma')
        for name, theta in models.items():
            ll, p = _logit_loglik(theta, *test)
            top1 = float((p.argmax(axis=1) == test[2]).mean())
            print(f'  {name:16} {ll.mean():14.3f}  {top1:5.1%}  '
                  + '  '.join(f'{t:6.2f}' for t in theta[:4]) + f'  {theta[4]:6.2f}')
        theta = models['links + penalty']
        params['discard'][kind] = {**dict(zip(FEATURES, map(float, theta[:4]))),
                                   'gamma': float(theta[4])}

        # Takes and May-Is
        for event in ('take', 'may_i'):
            def design(part):
                return _take_design([(h, c, o) for _, e, h, c, o, _ in split[part] if e == event],
                                    low)
            (Xtr, ytr), (Xte, yte) = design('train'), design('test')
            theta = fit_take(Xtr, ytr)
            ll, p = _take_loglik(theta, Xte, yte)
            rate = ytr.mean()
            base = (yte * np.log(rate) + (1 - yte) * np.log(1 - rate)).mean()
            print(f'  {event:7} {len(ytr)} fitted, {len(yte)} held out, rate {rate:.3f}: '
                  f'log-lik {ll.mean():.3f} (constant rate {base:.3f}), AUC {_auc(p, yte):.3f}; '
                  f'bias {theta[0]:.2f} ' + ' '.join(f'{f} {t:.2f}' for f, t in
                                                      zip(FEATURES, theta[1:5]))
                  + f' low {theta[5]:.2f}')
            params[event][kind] = {'bias': float(theta[0]),
                                   **dict(zip(FEATURES, map(float, theta[1:5]))),
                                   'low': float(theta[5])}

    with open(PARAMS_FILE, 'w') as f:
        json.dump(params, f, indent=2)
    print(f'\nWritten to {PARAMS_FILE}')


if __name__ == '__main__':
    main()
