"""
The behaviour model (bayesian_agent_theory.md, Section 2, "One behaviour model,
two directions"): how likely a player holding certain cards is to discard or take
each card. The BayesianAgent (designed but not built) was to use it backwards
(updating its belief from what opponents do) and forwards (predicting what they
will let go or take, for the availability model); the OpenHandAgent uses it
forwards on the true hands.

Everything is built from link counts: for each card c, how many cards in a hand
are related to it,
  S   - the same rank (towards a set)
  R_d - the same suit, d = 1, 2 or 3 positions apart (towards a run; the Ace is
        next to both the 2 and the King)
A hand may be exact counts or expected copies (an inferred belief): the counts are
linear in the hand, so both work the same way.

Discards: a player discards card c with chance proportional to
    copies(c) * exp(u(c)),   u(c) = -(w_S S + w_1 R_1 + w_2 R_2 + w_3 R_3) + gamma log penalty(c)
(counted without the card itself), so unlinked and costly cards go first.
Takes (the top discard, or a May-I): logistic in the same counts plus a low-card
(points swap) term. Parameters are fitted per kind of objective (sets only, runs
only, both) by fit_behaviour.py and saved in behaviour_params.json.
"""
import functools
import json
import os

import numpy as np

PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'behaviour_params.json')

FEATURES = ('set', 'run1', 'run2', 'run3')
KINDS = ('sets', 'runs', 'mixed')


def objective_kind(req_sets, req_runs):
    """Which kind of objective: 'sets' only, 'runs' only, or 'mixed'."""
    if req_runs == 0:
        return 'sets'
    if req_sets == 0:
        return 'runs'
    return 'mixed'


def link_counts(hand):
    """
    For every card (4 x 13), the related cards in `hand` (4 x 13 or 4 x 14, counts or
    expected copies): an array (4, 4, 13) of S, R_1, R_2, R_3. The card itself is
    included in S if held; subtract it when asking about a card in the hand.
    """
    h = np.asarray(hand, dtype=float)[:, :13]
    out = np.zeros((4, 4, 13))
    out[0] = h.sum(axis=0)[None, :]
    # Positions 0-13: the Ace sits at both ends
    pos = np.concatenate([h, h[:, :1]], axis=1)
    for d in (1, 2, 3):
        near = np.zeros((4, 14))
        near[:, d:] += pos[:, :-d]
        near[:, :-d] += pos[:, d:]
        by_rank = near[:, :13].copy()
        by_rank[:, 0] += near[:, 13]     # the Ace: low and high neighbours
        out[d] = by_rank
    return out


def penalty_log(config):
    """log penalty of every rank (13)."""
    return np.log([config.card_penalty(r) for r in range(13)])


@functools.lru_cache(maxsize=1)
def load_params():
    """The fitted parameters (see fit_behaviour.py), or None if not fitted yet."""
    if not os.path.exists(PARAMS_FILE):
        return None
    with open(PARAMS_FILE) as f:
        return json.load(f)


def discard_utility(hand, kind, config, params=None):
    """
    u(c) for every card (4 x 13) as a discard from `hand`: higher means more
    likely to be let go. Links count the rest of the hand (the card itself
    removed once).
    """
    params = params or load_params()['discard'][kind]
    links = link_counts(hand)
    # A card held isn't a link to itself; a card not held (one they might draw) is
    # linked to every copy of its rank they hold
    held = np.asarray(hand, dtype=float)[:, :13] > 0
    links[0] = np.where(held, np.maximum(links[0] - 1.0, 0.0), links[0])
    w = np.array([params[f] for f in FEATURES])
    return -np.tensordot(w, links, axes=1) + params['gamma'] * penalty_log(config)[None, :]


def let_go(hand, kind, config, params=None):
    """Relative chance (per copy) each card is discarded from `hand`: exp(u), 4 x 13."""
    u = discard_utility(hand, kind, config, params)
    return np.exp(u - u.max())


def take_chance(hand, kind, config, action='take', params=None):
    """
    The chance a player holding `hand` takes each card (4 x 13) when offered it:
    action 'take' (the top discard, as the active player) or 'may_i'.
    """
    params = params or load_params()[action][kind]
    links = link_counts(hand)
    w = np.array([params[f] for f in FEATURES])
    low = np.array([config.card_penalty(r) == config.points_two_to_seven
                    for r in range(13)], dtype=float)
    z = params['bias'] + np.tensordot(w, links, axes=1) + params['low'] * low[None, :]
    return 1.0 / (1.0 + np.exp(-z))
