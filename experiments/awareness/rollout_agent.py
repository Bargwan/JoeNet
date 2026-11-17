"""
EXPERIMENT: the ProbabilisticAgent, except that for discards from `min_circuit` on,
while not down, it chooses among its top EV candidates by Monte Carlo rollouts.

Rollouts are played on PlayerView.lookahead copies (the cards the agent can't see
reshuffled), so it uses public information only. Opponents follow the behaviour
model; the agent itself plays on as a HeuristicAgent. The field is narrowed in
stages: `plan` is a list of (candidates kept, rollouts added); every candidate
alive in a stage sees the same deals and policy seeds.
"""
import random

import numpy as np

from actions import Discard
from agents import ProbabilisticAgent
from rollout_lib import BehaviourPolicy, HeuristicPolicy, engine_at
from tensors import remove_card


class Mixed:
    def __init__(self, seed, me):
        self.me_idx, self.me, self.them = me, HeuristicPolicy(seed), BehaviourPolicy(seed)

    def act(self, ctx, state, i, legal):
        return (self.me if i == self.me_idx else self.them).act(ctx, state, i, legal)


def rollout(world, action, seed, me):
    ctx = world.clone()
    ctx.seed, ctx.rng = None, random.Random(seed)
    eng = engine_at(ctx, 'discard_phase')
    policy = Mixed(seed, me)
    rnd = ctx.current_round_idx
    before = [p.score for p in ctx.players]
    eng.apply(action)
    while ctx.current_round_idx == rnd and (d := eng.decider()) is not None:
        state, i = d
        eng.apply(policy.act(ctx, state, i, ctx.legal_actions(i, state)))
    pts = [p.score - b for p, b in zip(ctx.players, before)]
    return pts[me] - (sum(pts) - pts[me]) / (len(pts) - 1)


class RolloutAgent(ProbabilisticAgent):
    def __init__(self, *args, min_circuit=6, plan=((8, 25), (4, 25), (2, 150)), **kwargs):
        super().__init__(*args, **kwargs)
        self.min_circuit, self.plan = min_circuit, plan
        self.rollout_decisions = self.rollouts = self.switched = 0
        self._count = 0

    def _decide(self, state_id, view, legal):
        if (state_id == 'discard_phase' and not view.me.is_down
                and view.current_circuit >= self.min_circuit):
            choice = self._rollout_discard(view)
            if choice is not None:
                return choice
        return super()._decide(state_id, view, legal)

    def _rollout_discard(self, view):
        self._facts = None
        me, hand = view.player_idx, view.me.private_hand
        scored, seen = [], set()
        for card in view.me.hand_list:
            s, r = int(card.suit), int(card.rank)
            if (s, r % 13) in seen or not self._may_discard(hand, s, r, self._taken_this_turn):
                continue
            seen.add((s, r % 13))
            hypo = hand.copy()
            remove_card(hypo, s, r)
            scored.append((self._evaluate_hand_state(hypo, view, me), Discard(card.suit, card.rank)))
        if len(scored) < 2:
            return None
        scored.sort(key=lambda x: -x[0])
        alive = [a for _, a in scored]
        ev_pick = alive[0]
        total = {a: 0.0 for a in alive}
        used = 0
        self._count += 1
        for keep, add in self.plan:
            if used:
                alive.sort(key=lambda a: total[a])        # lowest points first; stable, so EV order breaks ties
            alive = alive[:keep]
            for j in range(used, used + add):
                seed = self._count * 100003 + j
                world = view.lookahead(seed)
                for a in alive:
                    total[a] += rollout(world, a, seed, me)
            self.rollouts += add * len(alive)
            used += add
        best = min(alive, key=lambda a: total[a])
        self.rollout_decisions += 1
        self.switched += best != ev_pick
        return best
