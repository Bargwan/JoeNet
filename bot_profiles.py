"""
The computer players as people play against them: the settings each bot is made
with, on top of its class's defaults. The web game and compare.py both use these.

A bot's level is its class: HeuristicAgent (Easy) or ProbabilisticAgent (Hard); a
class built on either gets the same settings. Each bot also has a temperament for
the game, which isn't shown: how readily it sits on a complete objective, hoping to
go down and out in one turn (HeuristicAgent._holding_back). This keeps a person who
waits to do the same from being safe, and the bots from being predictable.
- hasty: goes down at its first chance;
- steady: holds back now and then, mostly in [3,3], and not for long;
- patient: holds back often, and once someone is down waits a few circuits more
  for its spare cards to fit, so it often goes down and out in one turn.
"""
from agents import ProbabilisticAgent

# hold_back is the chance of holding, round by round:
#                          [3,3] [3,4] [4,4] [3,3,3] [3,3,4] [3,4,4] [4,4,4]
TEMPERAMENTS = {
    'hasty': {'hold_back': 0.0},
    'steady': {'hold_back': (0.6, 0.3, 0.15, 0.1, 0.2, 0.15, 0.1),
               'hold_wait': (1, 3), 'hold_threat': (2, 3)},
    'patient': {'hold_back': (1.0, 0.6, 0.3, 0.2, 0.4, 0.3, 0.2),
                'hold_wait': (4, 8), 'hold_threat': (1, 3)},
}
# A patient Hard bot holds back half as often after [3,3]: its own going-down choice
# already waits when waiting pays, so holding back on top makes it wait too long
# (in later rounds it was often caught with a full hand).
HARD_TEMPERAMENTS = {
    'patient': {**TEMPERAMENTS['patient'], 'hold_back': (1.0, 0.3, 0.15, 0.1, 0.2, 0.15, 0.1)},
}
# What each level plays with besides its temperament: the Easy bot keeps, of its
# equal discards, one that fits a meld an opponent seems to be building (from their
# pickups), to lay off once they are down.
EASY_SETTINGS = {'layoff_tiebreak': True}
HARD_SETTINGS = {}


def bot_settings(cls, temperament):
    """The settings a bot of class `cls` and this temperament is made with."""
    hard = issubclass(cls, ProbabilisticAgent)
    base = TEMPERAMENTS[temperament]
    if hard:
        base = HARD_TEMPERAMENTS.get(temperament, base)
    return {**base, **(HARD_SETTINGS if hard else EASY_SETTINGS)}


def make_bot(cls, temperament, random_seed=None):
    """A bot of class `cls` (HeuristicAgent or built on it) as people play against it."""
    return cls(random_seed=random_seed, **bot_settings(cls, temperament))
