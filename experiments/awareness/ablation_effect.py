"""
Ablation of the truth belief (step 3a): the OpenHandAgent with truth in only one
part of the belief, counting everywhere else. Matched deals, seat 0 vs HeuristicAgents.

Parts:
  locate   - where unseen cards are (availability model -> p_win)
  drawable - the stock's real contents (stock-card value, take vs draw, Key-card share in the threat)
  known    - opponents' exact hands for the reward (known_held)
  expected - down opponents' exact hands in the unlock threat (expected)

Usage: PYTHONPATH=.:experiments/awareness python experiments/awareness/ablation_effect.py N FIRST_SEED OUT.json [kinds...]
"""
import json
import math
import sys
import time
from multiprocessing import Pool

from agents import HeuristicAgent, ProbabilisticAgent
from belief_state import BeliefState
from engine import JoeEngine
from game_context import GameContext
from open_hand import OpenHandAgent, TruthBelief
from player_view import PlayerView

PARTS = ('locate', 'drawable', 'known', 'expected')


class PartTruth(TruthBelief):
    """Truth only in `parts`; counting answers everything else."""

    def __init__(self, view, game, parts):
        super().__init__(view, game)
        self.parts = parts
        self._count = BeliefState(view)

    def drawable(self, hand=None):
        return super().drawable(hand) if 'drawable' in self.parts else self._count.drawable(hand)

    def locate(self, unseen):
        return super().locate(unseen) if 'locate' in self.parts else self._count.locate(unseen)

    def known_held(self, i):
        return super().known_held(i) if 'known' in self.parts else self._count.known_held(i)

    def expected(self, place):
        return super().expected(place) if 'expected' in self.parts else self._count.expected(place)


class PartOpenAgent(OpenHandAgent):
    def __init__(self, *args, parts=PARTS, **kwargs):
        super().__init__(*args, **kwargs)
        self.parts = frozenset(parts)

    def _make_belief(self, view):
        return PartTruth(view, self._game, self.parts)


def make(kind):
    if kind == 'heuristic':
        return HeuristicAgent(random_seed=101)
    if kind == 'prob':
        return ProbabilisticAgent(random_seed=101)
    if kind == 'open':
        return OpenHandAgent(random_seed=101)
    if kind == 'all':
        return PartOpenAgent(random_seed=101, parts=PARTS)
    if kind.startswith('only_'):
        return PartOpenAgent(random_seed=101, parts=[kind[5:]])
    if kind.startswith('no_'):
        return PartOpenAgent(random_seed=101, parts=[p for p in PARTS if p != kind[3:]])
    raise ValueError(kind)


def play(task):
    kind, seed = task
    agents = [make(kind)] + [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(1, 4)]
    ctx = GameContext(num_players=4, seed=seed)
    eng = JoeEngine(ctx)
    eng.advance()
    t0 = time.perf_counter()
    while (d := eng.decider()) is not None:
        st, i = d
        eng.apply(agents[i].select_action(st, PlayerView(ctx, i), ctx.legal_actions(i, st)))
    scores = [p.score for p in ctx.players]
    return kind, seed, scores[0] - sum(scores[1:]) / 3, scores[0] <= min(scores), time.perf_counter() - t0


def ci(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, 1.96 * sd / math.sqrt(len(v))


def report(res, seeds):
    print(f"{len(seeds)} matched games, seeds {seeds[0]}-{seeds[-1]}")
    for k in res:
        vs_h = ci([res[k][s][0] - res['heuristic'][s][0] for s in seeds]) if 'heuristic' in res else (0, 0)
        vs_p = ci([res[k][s][0] - res['prob'][s][0] for s in seeds]) if 'prob' in res and k != 'prob' else (0, 0)
        print(f"{k:14} win {100 * sum(res[k][s][1] for s in seeds) / len(seeds):5.1f}% | vs Heuristic {vs_h[0]:6.1f} ± {vs_h[1]:4.1f}"
              f" | vs prob {vs_p[0]:6.1f} ± {vs_p[1]:4.1f} | {sum(res[k][s][2] for s in seeds) / len(seeds):.1f}s/game", flush=True)


if __name__ == '__main__':
    N, FIRST, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    kinds = tuple(sys.argv[4:])
    seeds = list(range(FIRST, FIRST + N))
    try:
        with open(OUT) as f:
            saved = {k: {int(s): v for s, v in d.items()} for k, d in json.load(f).items()}
    except FileNotFoundError:
        saved = {}
    with Pool(15) as p:
        for k in kinds:
            if k in saved and all(s in saved[k] for s in seeds):
                continue
            out = p.map(play, [(k, s) for s in seeds])
            saved[k] = {s: rest for _, s, *rest in out}
            with open(OUT, 'w') as f:
                json.dump(saved, f)
            report({kk: saved[kk] for kk in saved}, seeds)
