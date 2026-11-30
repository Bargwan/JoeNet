import textwrap
from pathlib import Path

import pytest

import compare
from agents import HeuristicAgent, ProbabilisticAgent

EXAMPLE = Path(__file__).resolve().parents[1] / "bots" / "example_bot.py"


def bot_file(tmp_path, body, name="mybot.py"):
    """Writes a bot module and returns its path."""
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


UNCHANGED = """
    from agents import HeuristicAgent

    class Same(HeuristicAgent):
        pass
"""


# --- Naming and loading bots ---

def test_easy_and_hard_name_the_two_bots():
    assert compare.load_agent("easy") is HeuristicAgent
    assert compare.load_agent("hard") is ProbabilisticAgent


def test_a_bot_is_loaded_from_a_file(tmp_path):
    path = bot_file(tmp_path, UNCHANGED)
    cls = compare.load_agent(f"{path}:Same")
    assert issubclass(cls, HeuristicAgent) and cls.__name__ == "Same"


def test_a_bot_file_can_import_a_helper_beside_it(tmp_path):
    bot_file(tmp_path, "VALUE = 7\n", name="joe_helper_for_test.py")
    path = bot_file(tmp_path, """
        from joe_helper_for_test import VALUE

        class Uses:
            value = VALUE

            def select_action(self, state_id, view, legal):
                return legal[0]
    """)
    assert compare.load_agent(f"{path}:Uses").value == 7


@pytest.mark.parametrize("spec, message", [
    ("medium", "FILE.py:ClassName"),
    ("no_such_file.py:Bot", "No such file"),
    ("{path}:Missing", "no class"),
    ("{path}:NotABot", "select_action"),
])
def test_a_bad_bot_name_is_explained(tmp_path, spec, message):
    path = bot_file(tmp_path, "class NotABot:\n    pass\n")
    with pytest.raises(ValueError, match=message):
        compare.load_agent(spec.format(path=path))


def test_a_bot_needs_no_random_seed_argument():
    class NoSeed:
        def select_action(self, state_id, view, legal):
            return legal[0]

    assert isinstance(compare.make_agent(NoSeed, 5), NoSeed)


def test_a_bot_is_given_a_seed_if_it_takes_one():
    class Seeded:
        def __init__(self, random_seed=None):
            self.seed = random_seed

    assert compare.make_agent(Seeded, 5).seed == 5


def test_the_default_baseline_is_the_bot_built_on(tmp_path):
    path = bot_file(tmp_path, """
        from agents import HeuristicAgent, ProbabilisticAgent

        class FromEasy(HeuristicAgent):
            pass

        class FromHard(ProbabilisticAgent):
            pass
    """)
    assert compare.default_baseline(f"{path}:FromEasy") == "easy"
    assert compare.default_baseline(f"{path}:FromHard") == "hard"


# --- Playing ---

def test_an_unchanged_bot_plays_exactly_as_its_baseline(tmp_path):
    path = bot_file(tmp_path, UNCHANGED)
    pairs = compare.run_games(f"{path}:Same", "easy", games=2, seed=11, workers=1)
    assert [seed for seed, _, _ in pairs] == [11, 12]
    for _, mine, base in pairs:
        assert mine.scores == base.scores
        assert len(mine.scores) == 4


def test_games_are_repeatable_and_work_across_processes():
    alone = compare.run_games(str(EXAMPLE) + ":ExampleBot", "easy", games=3, seed=5, workers=1)
    shared = compare.run_games(str(EXAMPLE) + ":ExampleBot", "easy", games=3, seed=5, workers=2)
    assert [(s, a.scores, b.scores) for s, a, b in alone] \
        == [(s, a.scores, b.scores) for s, a, b in shared]


def test_three_player_games():
    pairs = compare.run_games("easy", "easy", games=1, seed=3, players=3, workers=1)
    assert len(pairs[0][1].scores) == 3


def test_an_illegal_action_names_the_game(tmp_path):
    path = bot_file(tmp_path, """
        class Broken:
            def select_action(self, state_id, view, legal):
                return None
    """)
    with pytest.raises(compare.BotError, match="seed 21, round 1, .*seat 0: .*not legal"):
        compare.run_games(f"{path}:Broken", "easy", games=1, seed=21, workers=1)


def test_a_bot_may_not_change_its_hand(tmp_path):
    path = bot_file(tmp_path, """
        from agents import HeuristicAgent

        class Meddler(HeuristicAgent):
            def select_action(self, state_id, view, legal):
                view.me.private_hand[0, 1] += 1
                return super().select_action(state_id, view, legal)
    """)
    with pytest.raises(compare.BotError, match="changed its hand"):
        compare.run_games(f"{path}:Meddler", "easy", games=1, seed=1, workers=1)


# --- The web game's settings ---

SPY = """
    from agents import HeuristicAgent

    seen = []

    class Spy(HeuristicAgent):
        def __init__(self, random_seed=None, **settings):
            super().__init__(random_seed, **settings)
            seen.append((self.layoff_tiebreak, self.hold_back))
"""


def seats_seen(tmp_path, name, **options):
    """The (layoff_tiebreak, hold_back) the bot in seat 0 was made with, per deal."""
    path = bot_file(tmp_path, SPY, name=name)
    compare.run_games(f"{path}:Spy", "easy", games=12, seed=1, workers=1, **options)
    return compare.load_agent(f"{path}:Spy").__init__.__globals__["seen"]


def test_bots_play_as_in_the_web_game_with_temperaments_varying_by_deal(tmp_path):
    seen = seats_seen(tmp_path, "spy_web.py")
    assert all(tiebreak for tiebreak, _ in seen)
    assert len({str(hold_back) for _, hold_back in seen}) == 3


def test_plain_bots_have_no_web_game_settings(tmp_path):
    seen = seats_seen(tmp_path, "spy_plain.py", plain=True)
    assert seen == [(False, 0.0)] * 12


def test_temperaments_are_fixed_by_the_deal_and_differ_between_seats():
    draws = [compare.temperaments_for(seed, 4) for seed in range(50)]
    assert draws == [compare.temperaments_for(seed, 4) for seed in range(50)]
    assert all(len(d) == 4 for d in draws)
    assert any(len(set(d)) > 1 for d in draws)
    assert compare.temperaments_for(1, 4, plain=True) == [None] * 4


def test_an_unchanged_plain_bot_plays_exactly_as_its_baseline(tmp_path):
    path = bot_file(tmp_path, UNCHANGED)
    pairs = compare.run_games(f"{path}:Same", "easy", games=2, seed=11, workers=1, plain=True)
    assert all(mine.scores == base.scores for _, mine, base in pairs)


def test_an_unchanged_hard_bot_plays_exactly_as_its_baseline(tmp_path):
    path = bot_file(tmp_path, """
        from agents import ProbabilisticAgent

        class Same(ProbabilisticAgent):
            pass
    """)
    pairs = compare.run_games(f"{path}:Same", "hard", games=1, seed=2, workers=1)
    assert pairs[0][1].scores == pairs[0][2].scores


FIXED_SIGNATURE = """
    from agents import HeuristicAgent

    class Fixed(HeuristicAgent):
        def __init__(self, random_seed=None):
            super().__init__(random_seed)
"""


def test_a_bot_must_pass_the_settings_on(tmp_path, capsys):
    path = bot_file(tmp_path, FIXED_SIGNATURE)
    with pytest.raises(SystemExit):
        compare.main([f"{path}:Fixed", "--games", "1", "--workers", "1"])
    assert "**settings" in capsys.readouterr().err


def test_a_plain_run_needs_no_settings(tmp_path, capsys):
    path = bot_file(tmp_path, FIXED_SIGNATURE)
    compare.main([f"{path}:Fixed", "--games", "1", "--workers", "1", "--plain"])
    assert "plain bots" in capsys.readouterr().out


# --- Reporting ---

def pair(seed, mine, base):
    return seed, compare.GameResult(mine), compare.GameResult(base)


def test_summary_figures():
    pairs = [pair(1, (100, 200, 200, 200), (130, 200, 200, 200)),   # margin -100 against -70
             pair(2, (250, 200, 200, 200), (270, 200, 200, 200))]   # margin  +50 against +70
    summary = compare.summarise(pairs)
    mine, base = summary["bot"], summary["baseline"]
    assert (mine["points"], base["points"]) == (175, 200)
    assert (mine["margin"], base["margin"]) == (-25, 0)
    assert (mine["win_rate"], base["win_rate"]) == (50, 50)
    # Paired differences in margin: -30 and -20
    mean, half = summary["margin_diff"]
    assert mean == pytest.approx(-25)
    assert half == pytest.approx(1.96 * 5)
    assert summary["identical"] == 0


@pytest.mark.parametrize("diff, expected", [
    ((-5.0, 2.0), "better"),
    ((5.0, 2.0), "worse"),
    ((-1.0, 2.0), "no clear difference"),
    ((0.0, 0.0), "no clear difference"),
    ((-5.0, None), "too few games"),
])
def test_verdict_follows_the_interval(diff, expected):
    assert expected in compare.verdict(diff)


def test_one_game_has_no_interval():
    summary = compare.summarise([pair(1, (100, 200, 200, 200), (130, 200, 200, 200))])
    assert summary["margin_diff"] == (-30, None)


def test_command_line(tmp_path, capsys):
    path = bot_file(tmp_path, UNCHANGED)
    compare.main([f"{path}:Same", "--games", "2", "--workers", "1"])
    out = capsys.readouterr().out
    assert "baseline easy" in out
    assert "identical scores in 2 of 2 games" in out
    assert "no clear difference" in out


def test_command_line_rejects_a_bad_bot(capsys):
    with pytest.raises(SystemExit):
        compare.main(["no_such_file.py:Bot"])
    assert "No such file" in capsys.readouterr().err


def test_the_example_bot_changes_play():
    pairs = compare.run_games(str(EXAMPLE) + ":ExampleBot", "easy", games=3, seed=1, workers=1)
    assert any(mine.scores != base.scores for _, mine, base in pairs)
