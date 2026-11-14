"""
Measures the parameters of the ProbabilisticAgent's availability model
(bayesian_agent_theory.md, Section 4) from simulated games, and writes them to
availability_params.json:

- turns_left: for each number of players, round and circuit, the chance a player
  gets exactly k more turns this round (k = 0, 1, ...), counted from the start of
  one of their turns (not counting that turn).
- take_rate (alpha): per round, how often an active player takes the top discard
  when they may.
- may_i_rate (beta): per round, how often an eligible player calls May-I when
  offered one.

The games are the usual test match-up: a ProbabilisticAgent in seat 0 against
HeuristicAgents. (The committed parameters were measured with the earlier,
horizon-based ProbabilisticAgent, set to 25 circuits.) The rates come from the
HeuristicAgents only, since they describe the opponents.

Usage: python measure_availability.py [games per player count] [first seed]
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool

from actions import CallMayI, PickDiscard
from agents import HeuristicAgent, ProbabilisticAgent
from engine import JoeEngine
from game_context import GameContext
from player_view import PlayerView

MAX_CIRCUIT = 20   # circuits from here on share one row of the table
MAX_TURNS = 40     # longest tail kept in the table
MIN_SAMPLES = 50   # rows with fewer samples borrow from the row before
OUTPUT = 'availability_params.json'


def play(task):
    num_players, seed = task
    agents = [ProbabilisticAgent(random_seed=101)] + \
             [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(1, num_players)]
    ctx = GameContext(num_players=num_players, seed=seed)
    engine = JoeEngine(ctx)
    engine.advance()

    turn_starts = []   # (round, circuit, player) for every pickup decision
    takes = defaultdict(lambda: [0, 0])    # round -> [took, could take]
    may_is = defaultdict(lambda: [0, 0])   # round -> [called, offered]
    while (decision := engine.decider()) is not None:
        state_id, i = decision
        view = PlayerView(ctx, i)
        legal = ctx.legal_actions(i, state_id)
        action = agents[i].select_action(state_id, view, legal)
        r = ctx.current_round_idx
        if state_id == 'pickup_decision':
            turn_starts.append((r, ctx.current_circuit, i))
            if i != 0 and PickDiscard() in legal:
                takes[r][0] += action == PickDiscard()
                takes[r][1] += 1
        elif state_id == 'may_i_decision' and i != 0 and CallMayI() in legal:
            may_is[r][0] += action == CallMayI()
            may_is[r][1] += 1
        engine.apply(action)

    # k = how many more turns the same player got in the same round
    counts = []
    for n, (r, circuit, player) in enumerate(turn_starts):
        k = sum(1 for r2, _, p2 in turn_starts[n + 1:] if r2 == r and p2 == player)
        counts.append((r, min(circuit, MAX_CIRCUIT), min(k, MAX_TURNS)))
    return num_players, counts, dict(takes), dict(may_is)


def build_table(counts):
    """turns_left[round][circuit] = [P(k) for k = 0..MAX_TURNS]."""
    table = {}
    for r in range(7):
        rows = []
        for circuit in range(MAX_CIRCUIT + 1):
            hist = [0] * (MAX_TURNS + 1)
            for r2, c2, k in counts:
                if r2 == r and c2 == circuit:
                    hist[k] += 1
            total = sum(hist)
            if total < MIN_SAMPLES and rows:
                # Too few rounds last this long: the previous row, one circuit on,
                # given that the round hasn't ended yet
                shifted = rows[-1][1:] + [0.0]
                total = sum(shifted)
                rows.append([p / total for p in shifted] if total else [1.0] + [0.0] * MAX_TURNS)
            else:
                rows.append([h / total for h in hist] if total else [1.0] + [0.0] * MAX_TURNS)
        table[r] = rows
    return table


def rates(results):
    merged = defaultdict(lambda: [0, 0])
    for per_round in results:
        for r, (hit, total) in per_round.items():
            merged[r][0] += hit
            merged[r][1] += total
    return {r: merged[r][0] / merged[r][1] if merged[r][1] else 0.0 for r in range(7)}


if __name__ == '__main__':
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 70000
    tasks = [(n, first + g) for n in (3, 4) for g in range(games)]
    with Pool() as pool:
        results = pool.map(play, tasks)

    params = {'turns_left': {}, 'take_rate': {}, 'may_i_rate': {}}
    for n in (3, 4):
        mine = [res for res in results if res[0] == n]
        params['turns_left'][n] = build_table([c for _, counts, _, _ in mine for c in counts])
        params['take_rate'][n] = rates([t for _, _, t, _ in mine])
        params['may_i_rate'][n] = rates([m for _, _, _, m in mine])
    with open(OUTPUT, 'w') as f:
        json.dump(params, f)
    for n in (3, 4):
        print(f'{n} players: take rate', {r: round(v, 3) for r, v in params['take_rate'][n].items()})
        print(f'{n} players: May-I rate', {r: round(v, 3) for r, v in params['may_i_rate'][n].items()})
        first_turn = params['turns_left'][n]
        print(f'{n} players: expected turns left at circuit 0 by round',
              [round(sum(k * p for k, p in enumerate(first_turn[r][0])), 1) for r in range(7)])
