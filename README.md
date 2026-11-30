# JoeBot

Computer players for **Joe**, a Rummy game for three or four players, and the tools to find out which ideas make them play better.

## The game
Joe is played with two decks and no jokers. Each player is dealt 11 cards, and a game lasts seven rounds, each with its own objective made of **3s** (sets of three or more of a rank) and **4s** (runs of four or more in a suit):

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Objective | 3, 3 | 3, 4 | 4, 4 | 3, 3, 3 | 3, 3, 4 | 3, 4, 4 | 4, 4, 4 |

You **go down** by laying exactly that objective on the table, then shed your remaining cards onto anyone's melds. The round ends when someone runs out of cards, and everyone else scores penalty points for what they hold. Out of turn, you can call **May-I** to take a discard, at the cost of an extra card. The lowest total after seven rounds wins.

The full rules are in [`rules.md`](rules.md).

## What this project is trying to do
**The aim is a bot that plays Joe better than strong human players.** The bots are also the opponents in a web game of Joe, which runs this code on its server.

There are two so far:

| Bot | In the code | How it plays | Described in |
| :--- | :--- | :--- | :--- |
| **Easy** | `HeuristicAgent` | Rules of thumb, like a basic player | [`heuristic_agent_theory.md`](heuristic_agent_theory.md) |
| **Hard** | `ProbabilisticAgent` | Weighs each choice by its expected points | [`probabilistic_agent_theory.md`](probabilistic_agent_theory.md) |

Hard is much the stronger. Over 200 games against three Easy bots, it scored about 80 points a game less than an Easy bot did in the same seat, and won about half its games (an equal share is a quarter). To see this for yourself, which takes about five minutes on a 16-core computer:

```
uv run python compare.py hard --baseline easy --games 200
```

How either bot compares with a strong human player hasn't been measured.

### What has been learned
The obvious next step seemed to be using what opponents reveal about their hands. So far that has been worth little:

* **Knowing where the cards are** gained nothing measurable with the Hard bot's method, even when it could see every hand. Simulating the rest of the round did better on single decisions, but a guess built from public information recovered less than half of that gain, and the one bot built on simulation played worse.
* **Planning to lay cards off on melds opponents are about to lay** helped when their hands were visible (about 10 points a game). From public information it seemed to gain only 2–3 points, too little to be certain of.
* **Steering away from what the player before you is collecting** cost points, even with their hand visible.

These results come from particular methods, mostly tested against Easy bots. A better idea, or a better way of using one, may well succeed. Details are in Section 8 of [`bayesian_agent_theory.md`](bayesian_agent_theory.md).

## Test your own ideas
Have a theory about how to play Joe better? Turn it into a bot, then let thousands of games say whether it works.

* [Get it running](#1-get-it-running)
* [Start your bot](#2-start-your-bot)
* [How the bots are set up](#3-how-the-bots-are-set-up)
* [The decisions](#4-the-decisions)
* [What your bot can see](#5-what-your-bot-can-see)
* [Fair play](#6-fair-play)
* [Test it](#7-test-it)

### 1. Get it running
You need [`uv`](https://docs.astral.sh/uv/), which installs Python and the libraries for you. From the repository folder:

```
uv run python compare.py bots/example_bot.py:ExampleBot --games 200
```

This plays 200 deals twice, once with the example bot and once with the Easy bot, and reports the difference.

### 2. Start your bot
Copy [`bots/example_bot.py`](bots/example_bot.py) and build on one of the two existing bots:

| Bot | Build on this class | Name in commands | Speed to test |
| :--- | :--- | :--- | :--- |
| **Easy** | `HeuristicAgent` | `easy` | Fast |
| **Hard** | `ProbabilisticAgent` | `hard` | Much slower |

Change **one decision** and leave the rest to the bot you built on. You can then tell what made the difference.

#### Which method to change
| Built on | Override | Decides |
| :--- | :--- | :--- |
| `HeuristicAgent` (Easy) | `_choose_pickup(view, legal)` | Discard or stock |
| `HeuristicAgent` (Easy) | `_choose_other(state_id, view, legal)` | May-I, going down, table play, discard |
| `HeuristicAgent` (Easy) | `_discard_options(view, hand, held, exclude=None)` | Which cards it would pick its discard from, before it holds the objective or once it is down (also used to judge pickups) |
| `ProbabilisticAgent` (Hard) | `_decide(state_id, view, legal)` | Every decision |

Override these rather than `select_action`, which remembers the card just taken so the bot doesn't discard it straight away.

With the Hard bot, ask it for its own choice first, then change it where your theory applies. This one never calls a May-I in the first round:

```python
from actions import Pass
from agents import ProbabilisticAgent


class PatientBot(ProbabilisticAgent):
    def _decide(self, state_id, view, legal):
        action = super()._decide(state_id, view, legal)
        if state_id == "may_i_decision" and view.current_round_idx == 0:
            return Pass()
        return action
```

To try a different setting without changing any logic (the settings are described in each bot's `__init__`):

```python
from agents import ProbabilisticAgent


class CautiousBot(ProbabilisticAgent):
    def __init__(self, random_seed=None, **settings):
        super().__init__(random_seed, risk_weight=1.2, **settings)
```

If your bot has its own `__init__`, keep `**settings` and pass it on, as above: it carries the web game's settings ([How the bots are set up](#3-how-the-bots-are-set-up)). To override one of those, use `**{**settings, "hold_back": 0.0}`.

#### Writing one from scratch
A bot is any class with this method. It is given a decision and returns one of the actions in `legal`:

```python
class MyBot:
    def select_action(self, state_id, view, legal):
        return legal[0]
```

A new bot is made for every game, so anything it remembers lasts one game (all 7 rounds).

### 3. How the bots are set up
By default every bot, yours included, plays as in the web game ([`bot_profiles.py`](bot_profiles.py)):

* **Temperaments:** for each deal, every seat is drawn as *hasty* (goes down at its first chance), *steady* (now and then holds back, hoping to go down and out in one turn) or *patient* (often holds back). Your bot and the baseline get the same one.
* **Easy bots** also keep a card that may go on a meld an opponent is building, when choosing between equal discards.

So a bot that changes nothing scores exactly the same as its baseline. Two things to watch:

* If you replace the going-down decision, your bot only holds back if you keep that behaviour. The example bot never does. To keep it, return `super()`'s choice whenever you don't want to change it.
* `--plain` turns these settings off for every seat. The earlier experiments in this repository used plain bots.

### 4. The decisions
| `state_id` | The question | `legal` holds (see `actions.py`) |
| :--- | :--- | :--- |
| `pickup_decision` | Take the discard, or draw? | `PickStock()`, and `PickDiscard()` if it can be taken |
| `may_i_decision` | Call May-I? | `CallMayI()`, `Pass()` |
| `go_down_decision` | Go down now? (asked only when you hold the objective) | a `GoDown(melds)` for each way, `Wait()` |
| `table_play_phase` | Place a card on the table? (once down) | `Place(suit, rank, destination)` choices, `EndTablePlay()` |
| `discard_phase` | Which card goes? | `Discard(suit, rank)` for each card held |

### 5. What your bot can see
`view` is everything a player at the table may know ([`player_view.py`](player_view.py)).

| Use | What it is |
| :--- | :--- |
| `view.me.hand_list` | Your cards (each has `.suit` and `.rank`) |
| `view.me.private_hand` | Your hand as counts: 4 suits × 14 columns |
| `view.me.is_down` | Whether you have gone down |
| `view.player_idx` | Your seat |
| `view.objective` | `(sets, runs)` needed this round |
| `view.current_round_idx`, `view.current_circuit` | The round (0–6), and full circuits of the table played in it |
| `view.players` | Every seat; for opponents: `hand_size`, `is_down`, `score`, `may_is_used` |
| `view.top_discard`, `view.top_discard_available` | The top discard, and whether it can be taken |
| `view.discard_pile`, `view.stock_size` | Every discard (bottom first), and cards left in the stock |
| `view.sets_on_table`, `view.runs_on_table` | The melds on the table and who laid them |
| `view.player_pickup_counts[seat]` | The cards a player has picked up this round |
| `view.player_discard_counts[seat]` | The cards a player has discarded this round |
| `view.player_thrown_back_counts[seat]` | Stock cards a player threw straight back |
| `view.player_laid_counts[seat]` | The cards a player has laid on the table this round |
| `view.is_key_card(suit, rank)` | Whether a card fits on the table |
| `view.lookahead()` | A copy of the game for trying moves, with hidden cards reshuffled |

* **Suits** are 0–3: Spades, Hearts, Clubs, Diamonds. **Ranks** are 0–12: Ace, Two, … King.
* **Count tables** have columns 0 = Ace (low), 1 = Two, … 12 = King, 13 = Ace (high). An Ace appears in both 0 and 13.
* **The next player** to play after you is seat `(view.player_idx + 1) % view.num_players`.

`melds.py` finds melds in a hand: `find_melds(hand, sets, runs)` returns one way to meet that many sets and runs, or `None`.

### 6. Fair play
* **Don't look at hidden cards.** Python can't stop you, so it is on trust: nothing starting with an underscore on `view` (such as `view._ctx`), no `get_oracle_truth`, and nothing from `open_hand.py`. A bot that peeks will look brilliant and teach us nothing.
* **Don't change your hand directly.** Copy first (`hand = view.me.private_hand.copy()`). `compare.py` stops with an error if a bot changes it.
* **Keep it repeatable.** For random choices, accept `random_seed` in `__init__` and use `random.Random(random_seed)`. Built on `easy` or `hard`, use `self.rng`.
* **Play like a person.** Moves such as taking a discard and throwing it straight back count as bugs, even if they score well.

### 7. Test it
```
uv run python compare.py bots/my_bot.py:MyBot --games 1500
```

| Option | Meaning | Default |
| :--- | :--- | :--- |
| `--games N` | Deals to play | 100 |
| `--vs easy` / `hard` | The opponents | `easy` |
| `--baseline NAME` | What to compare with: `easy`, `hard` or `FILE.py:ClassName` | `hard` if built on the Hard bot, else `easy` |
| `--seed N` | The first deal; the same seed gives the same deals | 1 |
| `--players 3` / `4` | Players at the table | 4 |
| `--plain` | Bots without the web game's settings | off |
| `--workers N` | Processes to use | all cores but one |

For each deal, your bot plays seat 0 once and the baseline plays it once, against the same opponents. Comparing like with like removes much of the luck of the cards.

#### Reading the result
* **Points per game:** your total over 7 rounds. Lower is better.
* **Margin vs opponents:** your points minus the opponents' average. Below zero means you are ahead. The verdict uses this.
* **Games won:** how often you had the lowest score. An equal share is 25% with 4 players.
* **Difference:** your bot minus the baseline. For margin and points, **negative is good**; for win rate, positive is good.
* **± figure:** the 95% interval. `-6.0 ± 4.0` means the real difference is probably between -10 and -2, so the bot is better. `-3.0 ± 8.0` could go either way: "no clear difference".
* **Identical scores:** deals where both finished with the same scores. If that is all of them, your change probably never took effect.

#### How many games
The luck in Joe is large. For one change to the Easy bot, 1500 deals gave an interval of about ±8 points. Four times the deals halves the interval, so ±2 takes about 25,000. A change that alters fewer decisions usually gives a narrower interval.

Rough times on a 16-core computer for 1500 deals, estimated from shorter runs:

| Your bot and baseline | Opponents | Time |
| :--- | :--- | :--- |
| Easy | Easy | 2 minutes |
| Hard | Easy | 1¼ hours |
| Hard | Hard | 5 hours or more |

#### Don't fool yourself
* Try enough ideas and some will look good by luck: about 1 useless change in 20 falls outside the interval.
* Once a version looks better, **confirm it on fresh deals** with a seed you haven't used, such as `--seed 100000`.
* To see whether a second version improves on your first, use `--baseline bots/my_bot.py:FirstVersion`.
* Check it against `--vs hard` too. A trick that exploits weak opponents may not survive strong ones.

#### When something goes wrong
An error names the deal, round and decision. To replay just that deal, with breakpoints working:

```
uv run python compare.py bots/my_bot.py:MyBot --games 1 --seed 42 --workers 1
```

## Finding your way around
| File | What it holds |
| :--- | :--- |
| [`rules.md`](rules.md) | The rules of Joe, the authority on how the game behaves |
| [`spec.md`](spec.md) | How the code is organised |
| [`agents.py`](agents.py) | The bots |
| [`heuristic_agent_theory.md`](heuristic_agent_theory.md) | The Easy bot's rules |
| [`probabilistic_agent_theory.md`](probabilistic_agent_theory.md) | The maths behind the Hard bot |
| [`bayesian_agent_theory.md`](bayesian_agent_theory.md) | A design for a bot that tracks hidden cards, and the experiments after which it was not built |

To run the tests: `uv run --group dev pytest`.
