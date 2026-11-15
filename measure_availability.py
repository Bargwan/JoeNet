"""
Measures the parameters of the ProbabilisticAgent's availability model
(bayesian_agent_theory.md, Section 4) from simulated games, and writes them to
availability_params.json:

- turns_left: for each number of players, round and circuit, the chance a player
  gets exactly k more turns this round (k = 0, 1, ...) before another player ends
  it, counted from the start of one of their turns (not counting that turn). A
  round the player ended themselves (by going out) is censored: it says only that
  the others hadn't ended it by then. The table is a Kaplan-Meier estimate, so a
  strong player who often goes out first doesn't make rounds look shorter.
- take_rate (alpha): per round, how often an active player takes the top discard
  when they may.
- may_i_rate (beta): per round, how often an eligible player calls May-I when
  offered one.
- run_end_rate (epsilon): per round, the chance an open run end on the table is
  extended during one player's turn (by any player).
- drawn_discard_rate: per round, [not down, down]: how often a player who drew
  from the stock discards the card they drew. Players throw back an unwanted draw
  far more often than any one card already in their hand (about 0.3-0.5 against
  0.08 while not down), so a card in the stock reaches the next player this way.

The games are the usual test match-up: a ProbabilisticAgent in seat 0 against
HeuristicAgents. (The committed parameters were measured with the availability-
model ProbabilisticAgent, undown_threat 0.065, on seeds 70000 on; a second pass
with the agent using them changed nothing beyond noise.) The rates come from the
HeuristicAgents only, since they describe the opponents.

Usage: python measure_availability.py [games per player count] [first seed] [names...]
Naming parameters (e.g. run_end_rate) measures and replaces only those, keeping
the others in availability_params.json.
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from actions import CallMayI, PickDiscard, PickStock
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
    enders = {}        # round -> the player who ended it
    takes = defaultdict(lambda: [0, 0])    # round -> [took, could take]
    may_is = defaultdict(lambda: [0, 0])   # round -> [called, offered]
    run_ends = defaultdict(lambda: [0, 0])  # round -> [ends extended, open ends]
    ends_at_start = None  # (round, [(run, low, high)]) at the start of the last turn
    # round -> [[threw back, drew] not down, [threw back, drew] down]
    drawn = defaultdict(lambda: [[0, 0], [0, 0]])
    hand_at_draw = {}   # player -> (round, ids of their cards) if they chose the stock
    while (decision := engine.decider()) is not None:
        state_id, i = decision
        view = PlayerView(ctx, i)
        legal = ctx.legal_actions(i, state_id)
        action = agents[i].select_action(state_id, view, legal)
        r = ctx.current_round_idx
        # The drawn card: the one new card between choosing the stock and discarding
        # (others may call a May-I first, so it isn't dealt at once)
        if i != 0 and state_id == 'pickup_decision':
            hand_at_draw[i] = ((r, {id(c) for c in ctx.players[i].hand_list})
                               if action == PickStock() else None)
        elif i != 0 and state_id == 'discard_phase' and hand_at_draw.get(i) \
                and hand_at_draw[i][0] == r:
            new = [c for c in ctx.players[i].hand_list if id(c) not in hand_at_draw[i][1]]
            if len(new) == 1:
                cell = drawn[r][int(ctx.players[i].is_down)]
                cell[0] += (int(action.suit), int(action.rank) % 13) == \
                           (int(new[0].suit), int(new[0].rank) % 13)
                cell[1] += 1
            hand_at_draw[i] = None
        if state_id == 'pickup_decision':
            if ends_at_start is not None and ends_at_start[0] == r:
                for run, low, high in ends_at_start[1]:
                    if low > 0:
                        run_ends[r][0] += run.low < low
                        run_ends[r][1] += 1
                    if high < 13:
                        run_ends[r][0] += run.high > high
                        run_ends[r][1] += 1
            ends_at_start = (r, [(run, run.low, run.high) for run in ctx.runs_on_table])
            turn_starts.append((r, ctx.current_circuit, i))
            if i != 0 and PickDiscard() in legal:
                takes[r][0] += action == PickDiscard()
                takes[r][1] += 1
        elif state_id == 'may_i_decision' and i != 0 and CallMayI() in legal:
            may_is[r][0] += action == CallMayI()
            may_is[r][1] += 1
        engine.apply(action)
        if ctx.current_round_idx != r:
            enders[r] = i
    enders.setdefault(r, i)   # the last round ends the game

    # k = how many more turns the same player got in the same round; censored if
    # they ended the round themselves
    counts = []
    for n, (r, circuit, player) in enumerate(turn_starts):
        k = sum(1 for r2, _, p2 in turn_starts[n + 1:] if r2 == r and p2 == player)
        censored = enders.get(r) == player
        counts.append((r, min(circuit, MAX_CIRCUIT), min(k, MAX_TURNS), censored))
    return num_players, counts, dict(takes), dict(may_is), dict(run_ends), dict(drawn)


def kaplan_meier(observations):
    """
    [P(k) for k = 0..MAX_TURNS] from (k, censored) pairs: a censored k means at
    least k more turns. The chance left after the last end seen goes to the
    longest k seen.
    """
    ended = [0] * (MAX_TURNS + 1)
    seen = [0] * (MAX_TURNS + 1)
    for k, censored in observations:
        seen[k] += 1
        ended[k] += not censored
    at_risk = len(observations)
    surviving = 1.0
    probs = [0.0] * (MAX_TURNS + 1)
    for k in range(MAX_TURNS + 1):
        if at_risk > 0:
            p_end = surviving * ended[k] / at_risk
            probs[k] = p_end
            surviving -= p_end
        at_risk -= seen[k]
    # Chance left after the last end seen (only censored rounds lasted longer)
    probs[max(k for k in range(MAX_TURNS + 1) if seen[k])] += surviving
    return probs


def build_table(counts):
    """turns_left[round][circuit] = [P(k) for k = 0..MAX_TURNS]."""
    table = {}
    for r in range(7):
        rows = []
        for circuit in range(MAX_CIRCUIT + 1):
            observations = [(k, censored) for r2, c2, k, censored in counts
                            if r2 == r and c2 == circuit]
            hist = kaplan_meier(observations) if observations else [0.0] * (MAX_TURNS + 1)
            total = len(observations)
            if total < MIN_SAMPLES and rows:
                # Too few rounds last this long: the previous row, one circuit on,
                # given that the round hasn't ended yet
                shifted = rows[-1][1:] + [0.0]
                total = sum(shifted)
                rows.append([p / total for p in shifted] if total else [1.0] + [0.0] * MAX_TURNS)
            else:
                rows.append(hist if total else [1.0] + [0.0] * MAX_TURNS)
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
    only = set(sys.argv[3:])
    tasks = [(n, first + g) for n in (3, 4) for g in range(games)]
    with Pool() as pool:
        results = pool.map(play, tasks)

    params = {'turns_left': {}, 'take_rate': {}, 'may_i_rate': {}, 'run_end_rate': {},
              'drawn_discard_rate': {}}
    for n in (3, 4):
        mine = [res for res in results if res[0] == n]
        params['turns_left'][n] = build_table([c for _, counts, *_ in mine for c in counts])
        params['take_rate'][n] = rates([res[2] for res in mine])
        params['may_i_rate'][n] = rates([res[3] for res in mine])
        params['run_end_rate'][n] = rates([res[4] for res in mine])
        params['drawn_discard_rate'][n] = {
            r: [rates([{r: res[5][r][down]} for res in mine if r in res[5]])[r]
                for down in (0, 1)] for r in range(7)}
    if only:
        with open(OUTPUT) as f:
            saved = json.load(f)
        saved.update({name: params[name] for name in only})
        params = saved
    with open(OUTPUT, 'w') as f:
        json.dump(params, f)
    for name in ('take_rate', 'may_i_rate', 'run_end_rate', 'drawn_discard_rate'):
        for n in (3, 4):
            values = params[name][n] if n in params[name] else params[name][str(n)]
            print(f'{n} players: {name}', {r: (np.round(v, 3).tolist()) for r, v in values.items()})
