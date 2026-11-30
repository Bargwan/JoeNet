"""
Is a bot stronger than another? Plays each on the same deals, against the same
opponents, and reports the difference with a 95% interval (see writing_a_bot.md).

    uv run python compare.py bots/example_bot.py:ExampleBot --games 1500 --vs easy

A bot is named FILE.py:ClassName, or `easy` (HeuristicAgent) or `hard`
(ProbabilisticAgent). For every seed one game is played with the bot in seat 0 and
one with the baseline there; the other seats are `--vs` opponents in both.

Bots play as in the web game (bot_profiles.py), each seat's temperament drawn from
the seed; --plain makes every bot with its class's defaults instead.
"""
import argparse
import hashlib
import importlib.util
import inspect
import math
import multiprocessing
import random
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from tqdm import tqdm

from agents import HeuristicAgent, ProbabilisticAgent
from bot_profiles import TEMPERAMENTS, bot_settings, make_bot
from fast_engine import JoeEngine
from game_context import GameContext
from player_view import PlayerView

BUILT_IN = {"easy": HeuristicAgent, "hard": ProbabilisticAgent}
# The agents' random seeds, by seat, the same in every game
SEAT_SEEDS = (101, 200, 300, 400)


class BotError(RuntimeError):
    """A game that could not be finished; the message says which and why."""


# =========================================================================
# Loading bots
# =========================================================================

@cache
def _load_module(path):
    """Imports a bot file (once per process). It may import modules beside it."""
    name = f"joe_bot_{path.stem}_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}"
    folder = str(path.parent)
    if folder not in sys.path:
        sys.path.append(folder)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses and pickling look the module up
    spec.loader.exec_module(module)
    return module


def load_agent(spec):
    """The agent class a bot name stands for. Raises ValueError if there is none."""
    if spec in BUILT_IN:
        return BUILT_IN[spec]
    file_name, separator, class_name = spec.rpartition(":")
    if not separator or not file_name.endswith(".py"):
        raise ValueError(f"{spec!r}: name a bot as FILE.py:ClassName, easy or hard.")
    path = Path(file_name).resolve()
    if not path.is_file():
        raise ValueError(f"No such file: {file_name}")
    cls = getattr(_load_module(path), class_name, None)
    if not isinstance(cls, type):
        raise ValueError(f"{file_name} has no class {class_name}.")
    if not callable(getattr(cls, "select_action", None)):
        raise ValueError(f"{class_name} has no select_action method.")
    return cls


def make_agent(cls, seed, temperament=None):
    """
    A fresh agent, given `random_seed` if its constructor accepts it. With a
    temperament, a bot built on HeuristicAgent also gets its web game settings
    (see bot_profiles); raises ValueError if its constructor won't take them.
    """
    parameters = inspect.signature(cls).parameters
    takes_any = any(p.kind == p.VAR_KEYWORD for p in parameters.values())
    if temperament is not None and issubclass(cls, HeuristicAgent):
        needed = {"random_seed", *bot_settings(cls, temperament)}
        if not (takes_any or needed <= parameters.keys()):
            raise ValueError(
                f"{cls.__name__}.__init__ must accept **settings and pass them to "
                "super().__init__ (or use --plain).")
        return make_bot(cls, temperament, random_seed=seed)
    if takes_any or "random_seed" in parameters:
        return cls(random_seed=seed)
    return cls()


def default_baseline(spec):
    """`hard` for a bot built on the ProbabilisticAgent, otherwise `easy`."""
    return "hard" if issubclass(load_agent(spec), ProbabilisticAgent) else "easy"


# =========================================================================
# Playing
# =========================================================================

@dataclass(frozen=True)
class GameResult:
    """One game's final scores by seat; seat 0 is the one measured."""
    scores: tuple

    @property
    def points(self):
        return self.scores[0]

    @property
    def margin(self):
        """Seat 0's score minus the opponents' average: below zero is ahead."""
        return self.scores[0] - sum(self.scores[1:]) / (len(self.scores) - 1)

    @property
    def won(self):
        """Lowest score, ties included."""
        return self.scores[0] == min(self.scores)


def _hand_of(view):
    return view.me.private_hand.tobytes(), tuple(view.me.hand_list)


def temperaments_for(seed, players, plain=False):
    """
    Each seat's temperament in the deal with this seed, drawn at random as in a
    mixed web game; the bot and the baseline get the same. None for plain bots.
    """
    if plain:
        return [None] * players
    pick = random.Random(seed * 7 + 3)
    return [pick.choice(sorted(TEMPERAMENTS)) for _ in range(players)]


def play_game(spec, vs, seed, players, plain=False):
    """One full game with bot `spec` in seat 0 and `vs` bots in the other seats."""
    classes = [load_agent(spec)] + [load_agent(vs)] * (players - 1)
    temperaments = temperaments_for(seed, players, plain)
    agents = [make_agent(cls, SEAT_SEEDS[i], temperaments[i]) for i, cls in enumerate(classes)]
    ctx = GameContext(num_players=players, seed=seed)
    engine = JoeEngine(ctx)
    engine.advance()
    while (decision := engine.decider()) is not None:
        state_id, seat = decision
        try:
            view = PlayerView(ctx, seat)
            before = _hand_of(view)
            action = agents[seat].select_action(state_id, view,
                                                ctx.legal_actions(seat, state_id))
            if _hand_of(view) != before:
                raise RuntimeError("the agent changed its hand (copy view.me.private_hand "
                                   "or view.me.hand_list before changing it)")
            engine.apply(action)
        except Exception as error:
            raise BotError(
                f"{spec}, seed {seed}, round {ctx.current_round_idx + 1}, {state_id}, "
                f"seat {seat}: {type(error).__name__}: {error}") from error
    return GameResult(tuple(p.score for p in ctx.players))


def _play_pair(task):
    """Pool task: one deal played by the bot and by the baseline."""
    bot, baseline, vs, seed, players, plain = task
    return (seed, play_game(bot, vs, seed, players, plain),
            play_game(baseline, vs, seed, players, plain))


def run_games(bot, baseline, vs="easy", games=100, seed=1, players=4, workers=None,
              progress=False, plain=False):
    """
    [(seed, bot's GameResult, baseline's GameResult)] for seeds seed .. seed+games-1,
    in seed order. `workers`: processes to use (default: all cores but one); 1 plays
    in this process, so a debugger can follow it. `plain`: no web game settings.
    """
    tasks = [(bot, baseline, vs, s, players, plain) for s in range(seed, seed + games)]
    workers = workers or max(1, multiprocessing.cpu_count() - 1)
    bar = dict(total=games, desc="Playing", unit="deal", ncols=80, disable=not progress)
    if workers == 1:
        return list(tqdm(map(_play_pair, tasks), **bar))
    with multiprocessing.Pool(min(workers, games)) as pool:
        return sorted(tqdm(pool.imap_unordered(_play_pair, tasks), **bar), key=lambda p: p[0])


# =========================================================================
# Reporting
# =========================================================================

def _mean(values):
    return sum(values) / len(values)


def _interval(differences):
    """(mean, half-width of its 95% interval), the half-width None for one value."""
    mean, n = _mean(differences), len(differences)
    if n < 2:
        return mean, None
    variance = sum((d - mean) ** 2 for d in differences) / (n - 1)
    return mean, 1.96 * math.sqrt(variance / n)


def summarise(pairs):
    """
    The figures for run_games' results: `bot` and `baseline` averages, the paired
    differences (bot minus baseline) as (mean, half-width), and how many deals
    ended with identical scores.
    """
    def averages(results):
        return {"points": _mean([r.points for r in results]),
                "margin": _mean([r.margin for r in results]),
                "win_rate": 100 * _mean([r.won for r in results])}

    bot = [mine for _, mine, _ in pairs]
    baseline = [base for _, _, base in pairs]
    both = list(zip(bot, baseline, strict=True))
    return {
        "games": len(pairs),
        "bot": averages(bot),
        "baseline": averages(baseline),
        "margin_diff": _interval([a.margin - b.margin for a, b in both]),
        "points_diff": _interval([a.points - b.points for a, b in both]),
        "win_rate_diff": _interval([100 * (a.won - b.won) for a, b in both]),
        "identical": sum(a.scores == b.scores for a, b in both),
    }


def verdict(difference):
    """What a (mean, half-width) difference in points shows. Lower points are better."""
    mean, half = difference
    if half is None:
        return "too few games to say"
    if mean + half < 0:
        return "better than the baseline"
    if mean - half > 0:
        return "worse than the baseline"
    return "no clear difference"


def _print_report(summary, name, baseline):
    bot, base = summary["bot"], summary["baseline"]
    rows = [("Points per game", "points", "{:.1f}"),
            ("Margin vs opponents", "margin", "{:+.1f}"),
            ("Games won (%)", "win_rate", "{:.1f}")]
    width = max(12, len(name) + 2)
    print(f"\n{'':22}{name:>{width}}{'baseline':>{width}}")
    for label, key, form in rows:
        print(f"{label:22}{form.format(bot[key]):>{width}}{form.format(base[key]):>{width}}")

    print(f"\nDifference, {name} minus baseline (95% interval)")
    for label, key in (("Margin", "margin_diff"), ("Points", "points_diff"),
                       ("Win rate (%)", "win_rate_diff")):
        mean, half = summary[key]
        spread = "" if half is None else f" ± {half:.1f}"
        print(f"  {label:20}{mean:+.1f}{spread}")
    print(f"  identical scores in {summary['identical']} of {summary['games']} games")

    print(f"\nVerdict (on margin; lower is better): {verdict(summary['margin_diff'])}")
    if 1 < summary["games"] < 100:
        print("Fewer than 100 games: treat the interval and verdict as rough.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare a Joe bot with a baseline on the same deals.")
    parser.add_argument("bot", help="FILE.py:ClassName, easy or hard")
    parser.add_argument("--baseline", help="what to compare it with, named the same way "
                        "(default: hard for a bot built on ProbabilisticAgent, else easy)")
    parser.add_argument("--vs", choices=sorted(BUILT_IN), default="easy",
                        help="the opponents (default: easy)")
    parser.add_argument("--games", type=int, default=100, help="deals to play (default: 100)")
    parser.add_argument("--seed", type=int, default=1, help="first deal's seed (default: 1)")
    parser.add_argument("--players", type=int, choices=[3, 4], default=4)
    parser.add_argument("--plain", action="store_true", help="bots with their class's "
                        "defaults, not the web game's settings and temperaments")
    parser.add_argument("--workers", type=int,
                        help="processes (default: all cores but one; 1 for debugging)")
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be at least 1.")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1.")
    try:
        load_agent(args.bot)
        baseline = args.baseline or default_baseline(args.bot)
        # Make each bot once, so a constructor problem shows before any games
        for name in (args.bot, baseline):
            for temperament in [None] if args.plain else TEMPERAMENTS:
                make_agent(load_agent(name), 0, temperament)
    except ValueError as error:
        parser.error(str(error))

    settings = "plain bots" if args.plain else "web game settings"
    print(f"{args.bot} against baseline {baseline}: {args.players} players, {args.vs} "
          f"opponents, {settings}, {args.games} games "
          f"(seeds {args.seed}-{args.seed + args.games - 1})")
    pairs = run_games(args.bot, baseline, args.vs, args.games, args.seed, args.players,
                      args.workers, progress=True, plain=args.plain)
    name = args.bot.rpartition(":")[2]
    _print_report(summarise(pairs), name, baseline)


if __name__ == "__main__":
    main()
