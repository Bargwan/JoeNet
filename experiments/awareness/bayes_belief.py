"""
Experiment: a sampled Bayesian belief about opponents' hands (scratch, not project code).

Deals: the cards seat `me` hasn't seen are dealt at random among the opponents'
unknown cards and the stock; cards an opponent is publicly known to hold stay put.
Each deal is weighted by how well it explains what the opponents did this round
while not down (discards, taking or passing the top discard, May-I calls and
passes), using the behaviour model. An opponent's hand at the time of a past action
is rebuilt from the dealt hand: public departures since are added back, public
arrivals since are removed, and the rest is scaled down to the hand size they had
(cards drawn from the stock since can't be told apart).
"""
import numpy as np

import behaviour
from actions import CallMayI, PickDiscard
from belief_state import BeliefState
from player_view import PlayerView


class History:
    """The public actions of players who aren't down, for the current round."""

    def __init__(self, ctx):
        self.ctx, self.round, self.events = ctx, None, []

    def before(self, state, i, action, legal):
        ctx = self.ctx
        if ctx.current_round_idx != self.round:
            self.round, self.events = ctx.current_round_idx, []
        p = ctx.players[i]
        if p.is_down:
            return
        if state == 'pickup_decision' and PickDiscard() in legal:
            top = ctx.discard_pile[-1]
            kind, s, r, did = 'take', int(top.suit), int(top.rank) % 13, action == PickDiscard()
        elif state == 'may_i_decision':
            top = ctx.discard_pile[-1]
            kind, s, r, did = 'may_i', int(top.suit), int(top.rank) % 13, action == CallMayI()
        elif state == 'discard_phase':
            kind, s, r, did = 'discard', int(action.suit), int(action.rank) % 13, True
        else:
            return
        self.events.append((i, kind, s, r, did, *public(ctx, i), len(p.hand_list)))


def public(ctx, i):
    pick = ctx.player_pickup_counts[i][:, :13].astype(float)
    dep = (ctx.player_discard_counts[i][:, :13].astype(float) + ctx.player_laid_counts[i][:, :13])
    return pick, dep


def links_b(h):
    """behaviour.link_counts for a batch of hands (K, 4, 13) -> (K, 4, 4, 13)."""
    K = h.shape[0]
    out = np.zeros((K, 4, 4, 13))
    out[:, 0] = h.sum(axis=1)[:, None, :]
    pos = np.concatenate([h, h[:, :, :1]], axis=2)
    for d in (1, 2, 3):
        near = np.zeros((K, 4, 14))
        near[:, :, d:] += pos[:, :, :-d]
        near[:, :, :-d] += pos[:, :, d:]
        by_rank = near[:, :, :13].copy()
        by_rank[:, :, 0] += near[:, :, 13]
        out[:, d] = by_rank
    return out


def discard_logp(h, s, r, kind, config):
    """log chance of discarding (s, r) from each hand in the batch (which holds it)."""
    p = behaviour.load_params()['discard'][kind]
    links = links_b(h)
    links[:, 0] = np.where(h > 0, np.maximum(links[:, 0] - 1.0, 0.0), links[:, 0])
    w = np.array([p[f] for f in behaviour.FEATURES])
    u = -np.einsum('f,kfsr->ksr', w, links) + p['gamma'] * behaviour.penalty_log(config)[None, None, :]
    u -= u.max(axis=(1, 2), keepdims=True)
    e = h * np.exp(u)
    return np.log(np.maximum(e[:, s, r], 1e-300)) - np.log(e.sum(axis=(1, 2)))


def take_logp(h, s, r, did, kind, config, action):
    p = behaviour.load_params()[action][kind]
    links = links_b(h)[:, :, s, r]
    w = np.array([p[f] for f in behaviour.FEATURES])
    low = float(config.card_penalty(r) == config.points_two_to_seven)
    z = p['bias'] + links @ w + p['low'] * low
    return -np.logaddexp(0.0, -z if did else z)


def hand_then(h, event, now):
    """The expected hand (K, 4, 13) at the time of `event`, from hands now (K, 4, 13)."""
    _, kind, s, r, _, pick, dep, size = event
    pick_now, dep_now = now
    base = np.clip(h + (dep_now - dep) - (pick_now - pick), 0, None)
    known = np.clip(pick - dep, 0, None)
    if kind == 'discard':
        known = known.copy()
        known[s, r] = max(known[s, r], 1.0)
    known = np.minimum(known[None], base)
    spare = base.sum(axis=(1, 2)) - known.sum(axis=(1, 2))
    ratio = np.clip((size - known.sum(axis=(1, 2))) / np.maximum(spare, 1e-9), 0.0, 1.0)
    return known + (base - known) * ratio[:, None, None]


def log_likelihood(hands, ctx, history, me, use=('discard', 'take', 'may_i')):
    """hands: {opponent: (K, 4, 13)}. Returns the log weight of each deal (K)."""
    kind = behaviour.objective_kind(*ctx.config.objective_map[ctx.current_round_idx])
    total = np.zeros(next(iter(hands.values())).shape[0])
    now = {j: public(ctx, j) for j in hands}
    for ev in history.events:
        j, what, s, r, did = ev[:5]
        if j == me or what not in use:
            continue
        h = hand_then(hands[j], ev, now[j])
        if what == 'discard':
            total += discard_logp(h, s, r, kind, ctx.config)
        else:
            total += take_logp(h, s, r, did, kind, ctx.config, what)
    return total


def split(ctx, me):
    """(pinned cards per opponent, the pool of cards `me` hasn't seen, unknown slots per opponent)."""
    known = BeliefState(PlayerView(ctx, me)).known
    pinned, pool, slots = {}, [], {}
    for j in known:
        need = known[j][:, :13].astype(int).copy()
        pinned[j] = []
        mine = []
        for card in ctx.players[j].hand_list:
            s, r = int(card.suit), int(card.rank) % 13
            if need[s, r] > 0:
                need[s, r] -= 1
                pinned[j].append(card)
            else:
                mine.append(card)
        slots[j] = len(mine)
        pool += mine
    return pinned, pool + list(ctx.deck), slots


def counts(cards):
    t = np.zeros((4, 13))
    for c in cards:
        t[int(c.suit), int(c.rank) % 13] += 1
    return t


class Deals:
    """K random deals of the unseen cards, with weights from the opponents' actions."""

    def __init__(self, ctx, history, me, K, seed, use=('discard', 'take', 'may_i')):
        self.ctx, self.me = ctx, me
        self.pinned, pool, self.slots = split(ctx, me)
        rng = np.random.default_rng(seed)
        M = len(pool)
        self.perm = rng.permuted(np.tile(np.arange(M), (K, 1)), axis=1)
        face = np.array([int(c.suit) * 13 + int(c.rank) % 13 for c in pool])
        self.hands, a = {}, 0
        for j, n in self.slots.items():
            f = face[self.perm[:, a:a + n]]
            h = np.zeros((K, 52))
            np.add.at(h, (np.repeat(np.arange(K), n), f.ravel()), 1.0)
            self.hands[j] = h.reshape(K, 4, 13) + counts(self.pinned[j])[None]
            a += n
        self.logw = log_likelihood(self.hands, ctx, history, me, use) if use else np.zeros(K)
        w = np.exp(self.logw - self.logw.max())
        self.w = w / w.sum()
        self.ess = 1.0 / (self.w ** 2).sum()
        self.true = {j: counts(ctx.players[j].hand_list) for j in self.slots}
        self.true_logw = (log_likelihood({j: t[None] for j, t in self.true.items()}, ctx, history, me, use)[0]
                          if use else 0.0)

    def expected(self, j):
        return np.tensordot(self.w, self.hands[j], axes=1)

    def world(self, k, rng):
        """A copy of the game dealt as deal k (the stock in a fresh random order)."""
        copy = self.ctx.clone()
        pinned, pool, slots = split(copy, self.me)
        a = 0
        for j, n in slots.items():
            p = copy.players[j]
            p.hand_list.clear()
            p.private_hand.fill(0)
            p.receive_cards(pinned[j] + [pool[i] for i in self.perm[k, a:a + n]])
            a += n
        copy.deck = [pool[i] for i in self.perm[k, a:]]
        rng.shuffle(copy.deck)
        copy.seed, copy.rng = None, rng
        return copy


class ChainDeals(Deals):
    """
    K deals drawn from the belief by Metropolis sampling: each starts as a random deal
    and takes `steps` proposed swaps of one unknown hand card with another unseen
    card, accepted according to how well the new deal explains the opponents' actions.
    """

    def __init__(self, ctx, history, me, K, seed, use=('discard', 'take', 'may_i'), steps=400, power=1.0):
        super().__init__(ctx, history, me, K, seed, use)
        rng = np.random.default_rng(seed + 7)
        pool = split(ctx, me)[1]
        face = np.array([int(c.suit) * 13 + int(c.rank) % 13 for c in pool])
        M, sizes = len(pool), list(self.slots.items())
        H = sum(n for _, n in sizes)
        place = np.full(M, -1)
        a = 0
        for j, n in sizes:
            place[a:a + n] = j
            a += n
        rows = np.arange(K)
        cur = self.logw * power
        self.accepted = 0.0
        for _ in range(steps if use and H else 0):
            a, b = rng.integers(0, H, K), rng.integers(0, M, K)
            fa, fb = face[self.perm[rows, a]], face[self.perm[rows, b]]
            move = (place[a] != place[b]) & (fa != fb)
            prop = {j: h.copy() for j, h in self.hands.items()}
            for j in prop:
                flat = prop[j].reshape(K, 52)
                ka = rows[move & (place[a] == j)]
                flat[ka, fa[ka]] -= 1; flat[ka, fb[ka]] += 1
                kb = rows[move & (place[b] == j)]
                flat[kb, fb[kb]] -= 1; flat[kb, fa[kb]] += 1
            new = log_likelihood(prop, ctx, history, me, use) * power
            ok = move & (np.log(rng.random(K)) < new - cur)
            self.accepted += ok.mean() / steps
            for j in prop:
                self.hands[j][ok] = prop[j][ok]
            pa, pb = self.perm[rows[ok], a[ok]].copy(), self.perm[rows[ok], b[ok]].copy()
            self.perm[rows[ok], a[ok]], self.perm[rows[ok], b[ok]] = pb, pa
            cur = np.where(ok, new, cur)
        self.logw = cur
        self.w = np.full(K, 1.0 / K)
        self.ess = float(K)
