"""Play test: seat 0 (kind) vs three HeuristicAgents on matched deals.
Usage: PYTHONPATH=. python rollout_play.py N FIRST OUT.json kinds..."""
import json, math, sys, time
from multiprocessing import Pool
from agents import HeuristicAgent, ProbabilisticAgent
from engine import JoeEngine
from game_context import GameContext
from player_view import PlayerView
from rollout_agent import RolloutAgent


def make(kind):
    if kind == 'heuristic':
        return HeuristicAgent(random_seed=101)
    if kind == 'prob':
        return ProbabilisticAgent(random_seed=101)
    if kind == 'roll':
        return RolloutAgent(random_seed=101)
    if kind == 'roll_quick':
        return RolloutAgent(random_seed=101, plan=((4, 4), (2, 4)))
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
    a = agents[0]
    extra = [getattr(a, 'rollout_decisions', 0), getattr(a, 'rollouts', 0), getattr(a, 'switched', 0)]
    return kind, seed, scores[0] - sum(scores[1:]) / 3, scores[0] <= min(scores), time.perf_counter() - t0, *extra


def ci(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, 1.96 * sd / math.sqrt(len(v))


def report(res, seeds):
    print(f"{len(seeds)} matched games, seeds {seeds[0]}-{seeds[-1]}")
    for k in res:
        if not all(s in res[k] for s in seeds):
            continue
        line = f"{k:10} win {100 * sum(res[k][s][1] for s in seeds) / len(seeds):5.1f}%"
        for base in ('heuristic', 'prob'):
            if base in res and base != k and all(s in res[base] for s in seeds):
                m, h = ci([res[k][s][0] - res[base][s][0] for s in seeds])
                line += f" | points vs {base} {m:+6.1f} ± {h:4.1f}"
        n = len(seeds)
        line += (f" | {sum(res[k][s][2] for s in seeds) / n:.1f}s/game | rollout decisions {sum(res[k][s][3] for s in seeds) / n:.1f}/game,"
                 f" rollouts {sum(res[k][s][4] for s in seeds) / max(1, sum(res[k][s][3] for s in seeds)):.0f} each,"
                 f" switched {sum(res[k][s][5] for s in seeds) / max(1, sum(res[k][s][3] for s in seeds)):.2f}")
        print(line, flush=True)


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
            todo = [s for s in seeds if s not in saved.get(k, {})]
            for _, s, *rest in p.imap_unordered(play, [(k, s) for s in todo]):
                saved.setdefault(k, {})[s] = rest
                if len(saved[k]) % 50 == 0:
                    with open(OUT, 'w') as f:
                        json.dump(saved, f)
            with open(OUT, 'w') as f:
                json.dump(saved, f)
            report(saved, seeds)
