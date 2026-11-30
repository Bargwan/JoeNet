"""
A starting point for your own bot: the Easy bot with one decision changed.

The idea being tested: "go down as soon as you can". The Easy bot sometimes waits
if going down would leave it many cards, or to hold back (see bot_profiles.py);
this one never does either.

    uv run python compare.py bots/example_bot.py:ExampleBot --games 1500

Copy this file, rename the class and change the decision you have a theory about.
See writing_a_bot.md.
"""
from actions import GoDown
from agents import HeuristicAgent


class ExampleBot(HeuristicAgent):
    def _choose_other(self, state_id, view, legal):
        """Every decision except the pickup."""
        if state_id == "go_down_decision" and any(isinstance(a, GoDown) for a in legal):
            # The Easy bot's own choice of which melds to lay
            return self._choose_go_down(view, view.player_idx, legal)
        # Everything else as the Easy bot does it
        return super()._choose_other(state_id, view, legal)
