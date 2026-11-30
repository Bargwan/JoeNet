import random

import pytest

import bot_profiles
from agents import HeuristicAgent, ProbabilisticAgent


def test_the_easy_bot_has_the_layoff_tiebreak_and_the_hard_bot_does_not():
    easy = bot_profiles.make_bot(HeuristicAgent, "patient", random_seed=1)
    hard = bot_profiles.make_bot(ProbabilisticAgent, "patient", random_seed=1)
    assert easy.layoff_tiebreak and not hard.layoff_tiebreak


@pytest.mark.parametrize("cls, temperament, hold_back", [
    (HeuristicAgent, "hasty", 0.0),
    (ProbabilisticAgent, "hasty", 0.0),
    (HeuristicAgent, "steady", (0.6, 0.3, 0.15, 0.1, 0.2, 0.15, 0.1)),
    (ProbabilisticAgent, "steady", (0.6, 0.3, 0.15, 0.1, 0.2, 0.15, 0.1)),
    (HeuristicAgent, "patient", (1.0, 0.6, 0.3, 0.2, 0.4, 0.3, 0.2)),
    # A patient Hard bot holds back half as often after [3,3]
    (ProbabilisticAgent, "patient", (1.0, 0.3, 0.15, 0.1, 0.2, 0.15, 0.1)),
])
def test_each_temperament_sets_how_often_a_bot_holds_back(cls, temperament, hold_back):
    assert bot_profiles.make_bot(cls, temperament, random_seed=1).hold_back == hold_back


@pytest.mark.parametrize("temperament, wait, threat", [
    ("steady", (1, 3), (2, 3)),
    ("patient", (4, 8), (1, 3)),
])
def test_temperaments_set_how_long_a_bot_waits(temperament, wait, threat):
    for cls in (HeuristicAgent, ProbabilisticAgent):
        bot = bot_profiles.make_bot(cls, temperament, random_seed=1)
        assert (bot.hold_wait, bot.hold_threat) == (wait, threat)


def test_a_bot_built_on_another_gets_the_same_settings():
    class FromEasy(HeuristicAgent):
        pass

    class FromHard(ProbabilisticAgent):
        pass

    for child, parent in ((FromEasy, HeuristicAgent), (FromHard, ProbabilisticAgent)):
        for temperament in bot_profiles.TEMPERAMENTS:
            assert bot_profiles.bot_settings(child, temperament) \
                == bot_profiles.bot_settings(parent, temperament)


def test_the_seed_reaches_the_bot():
    bot = bot_profiles.make_bot(HeuristicAgent, "hasty", random_seed=9)
    assert bot.rng.random() == random.Random(9).random()


def test_changing_a_bots_settings_does_not_change_the_profiles():
    bot_profiles.bot_settings(HeuristicAgent, "patient")["hold_back"] = 0.0
    assert bot_profiles.bot_settings(HeuristicAgent, "patient")["hold_back"] != 0.0


def test_an_unknown_temperament_is_refused():
    with pytest.raises(KeyError):
        bot_profiles.make_bot(HeuristicAgent, "reckless")
