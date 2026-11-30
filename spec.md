# Specification: JoeBot

## 1. Overview
JoeBot builds computer players for **Joe**, a multiplayer imperfect-information Rummy variant. The rules are defined in [`rules.md`](rules.md); this document describes the code that implements them.

* **Goal:** an agent that plays Joe better than strong human players. The baseline is a rule-based `HeuristicAgent`; the strongest agent is the `ProbabilisticAgent`, which chooses moves by expected value. A `BayesianAgent` that tracks beliefs about hidden cards was designed but not built (Section 7.4). New ideas can be tried as separate bots (Section 8.1).
* **The game:** a Godot game (iOS, Android and web) where humans and bots play together, kept in the separate JoeGame repository. The Godot code is a client: a Python server there runs this repository's engine and agents.
* **Requirements:** Python 3.13+, `numpy`, `python-statemachine`, `tqdm`. Tests use `pytest`.

---

## 2. Repository Layout

| File | Purpose |
| :--- | :--- |
| `README.md` | Introduction to the project, and the guide to writing and testing your own bot. |
| `rules.md` | The rules of Joe. The authority on game behaviour. |
| `cards.py` | `Suit`, `Rank`, `Card` and the 104-card double deck. |
| `config.py` | `JoeConfig`: penalty points, round objectives, May-I limit, round cap. |
| `player.py` | `Player`: a hand, score and round status. |
| `tensors.py` | Helpers for 4 × 14 card-count tensors. |
| `melds.py` | Meld search: every way a hand can meet an objective (cached). |
| `game_context.py` | `GameContext`: the full game state and every rule that changes it. |
| `player_view.py` | `PlayerView`: what one player may know; what agents receive (Section 7). |
| `belief_state.py` | `BeliefState`: the counting-only belief tensor (where one player believes every card is), used by `ProbabilisticAgent`. |
| `availability.py` | The availability model: the chance of completing the objective from where each needed card is (used by `ProbabilisticAgent`). |
| `measure_availability.py` | Measures the availability model's parameters from games, into `availability_params.json`. |
| `behaviour.py` | The behaviour model: how likely a player holding certain cards is to discard or take each one. Built for the `BayesianAgent`; only the experiments use it. |
| `fit_behaviour.py` | Fits the behaviour model to the `HeuristicAgent`'s play, into `behaviour_params.json`. |
| `open_hand.py` | Experiment only: the `OpenHandAgent`, a `ProbabilisticAgent` that reads the hidden cards, to measure what knowing them is worth. |
| `actions.py` | The action types a player can take (Section 5). |
| `engine_driver.py` | `EngineDriver`: plays a game with action objects on either engine. |
| `engine.py` | The turn flow as a `python-statemachine` state machine (readable reference). |
| `fast_engine.py` | The same turn flow written by hand for speed. |
| `agents.py` | `RandomAgent`, `HeuristicAgent`, `ProbabilisticAgent`, and a `BayesianAgent` stub. |
| `bot_profiles.py` | The settings and temperaments of the bots people play against (Section 7.5). |
| `evaluate_arena.py` | Plays full games between agents and reports results for agent 0. |
| `run_arena.py` | Command-line entry point for the arena. |
| `tune_probabilistic.py` | Sweeps `ProbabilisticAgent` settings on matched deals (Section 8). |
| `compare.py` | Compares a bot with a baseline on the same deals (Section 8). |
| `bots/` | Bots built outside `agents.py`; `example_bot.py` is the template. |
| `probabilistic_agent_theory.md` | The maths behind `ProbabilisticAgent`. |
| `heuristic_agent_theory.md` | The rules behind `HeuristicAgent`. |
| `bayesian_agent_theory.md` | The `BayesianAgent` design, and the experiments after which it was not built. |
| `experiments/awareness/` | Scratch scripts behind those experiments (see its `README.md`). |
| `tests/` | The test suite (Section 9). |

---

## 3. Game State (`GameContext`, `Player`, `JoeConfig`)
`GameContext` is the single source of truth for one game. Every card move goes through it, and it applies every rule; the engines only decide whose decision it is.

### 3.1 Cards
* A `Card` has a `suit` (0-3: Spades, Hearts, Clubs, Diamonds), a `rank` (0-12: Ace, Two, …, King) and a `deck_index` (0 or 1). Its `id` (0-103) is unique across the double deck.
* The two copies of a card are interchangeable under the rules, so actions and melds identify cards by suit and rank only.

### 3.2 Count Tensors
Many fields are `4 x 14` count arrays: rows are suits, columns are positions `0 = Ace (low), 1 = Two, …, 12 = King, 13 = Ace (high)`. An Ace is counted in **both** column 0 and column 13, so runs can use it at either end. `tensors.add_card` / `remove_card` change a count while keeping the two columns in step, and `tensors.faces` lists the cards held (each Ace once).

### 3.3 State Held by `GameContext`
| Field | Meaning |
| :--- | :--- |
| `deck` | The stock; the top card is the end of the list (deals and draws both take from there). |
| `discard_pile` | Discards; the top card is the end of the list. |
| `top_discard_available` | Whether the top discard can be taken. False once it has been taken and the card beneath exposed (that card stays buried, `rules.md` Section 4). |
| `top_discarder_idx` | Who discarded the top card; `None` for the opening upcard. |
| `players` | `Player` objects (Section 3.4). |
| `sets_on_table`, `runs_on_table` | Each meld as a record with its cards and the player who laid it: `TableSet(rank, cards, owner)` and `TableRun(suit, low, high, cards, owner)` (runs by end positions, cards low end first; runs grow only at their ends). |
| `table_sets`, `table_runs` | Count tensors of the cards in sets and in runs: the running totals of the records. |
| `dead_cards` | Count tensor of discards that can no longer be taken (everything except an available top card). |
| `player_discard_counts`, `player_pickup_counts`, `player_laid_counts` | Per player, how many times each card was discarded, picked up (including May-Is) or laid on the table this round. Public; capped at 10. |
| `player_thrown_back_counts` | Per player, how many times each card was thrown back: discarded on the turn it was drawn from the stock (also counted as a discard). Public; capped at 10. `top_discard_thrown_back` says whether the top discard was. |
| `active_player_idx`, `dealer_idx`, `current_round_idx` | Whose turn it is, who dealt, and the round (0-6). |
| `turns_this_round` | Turns started this round. `current_circuit` is this divided by the number of players. |
| `stock_card_this_turn` | The card the active player drew from the stock this turn, if any (to tell a throw-back). |
| `may_i_target_idx`, `stock_draw_pending` | The May-I offer in progress, and whether the active player still has to draw from the stock. |
| `last_round_result`, `last_round_hands`, `last_round_down`, `last_round_circuits` | How the last round ended (`'out'`, `'stalemate'` or `'cap'`) and its final hands, kept because the next deal happens immediately. |

### 3.4 `Player`
Each hand is stored twice and kept in step: `hand_list` (the `Card` objects) and `private_hand` (a count tensor for fast meld searches). A player also has `score`, `is_down` and `may_is_used`.

### 3.5 `JoeConfig`
* Penalty points: `points_ace` (20), `points_eight_to_king` (10), `points_two_to_seven` (5); `card_penalty(rank)` gives one card's value.
* `objective_map`: round index → (sets needed, runs needed), e.g. `0: (2, 0)` for `[3, 3]`. `num_rounds` is its length (7).
* `max_may_is` (3): May-Is per player per round.
* `max_turns` (100): an engine safety net, not a rule. A round still running after this many circuits is ended and scored normally.

---

## 4. Rules Implemented in `GameContext`

### 4.1 Melds
A meld is a tuple:
* `('run', suit, start)`: 4 cards of `suit` at positions `start..start+3` (0 = low Ace, 13 = high Ace).
* `('set', rank)`: 3 cards of `rank`. Which suits doesn't matter, because any leftover card of that rank can go straight onto the set.

Melds are minimum size; longer melds are built by placing Key Cards afterwards.
* `melds.find_all_melds(tensor, sets, runs)` lists every distinct combination meeting an objective; `melds.find_melds` returns the first one. Both use the same search, cached by hand.
* `check_hand_objective(player_idx)`: whether a hand holds the round objective.
* `go_down(player_idx, melds)` lays the chosen melds, checking they exactly meet the objective with cards in hand (runs are worked out before sets, so a set never takes a card a run needs). It raises `ValueError` and changes nothing otherwise.

### 4.2 Placing Key Cards
* `placement_destinations(suit, rank)` lists where a card can go: `Destination.ON_SET`, `RUN_LOW_END`, `RUN_HIGH_END`. Choosing between two sets of the same rank, or between two runs sharing the same end, never changes what can be placed later, so these three cover every choice that matters.
* `is_key_card(suit, rank)`: whether a card fits anywhere.
* `execute_table_play` places a card at the chosen destination.
* `auto_place_cards` goes down (first valid melds) and places every Key Card, preferring runs; only the tests use it. Agents' look-ahead calls `go_down` with the melds it is trying, then `_place_key_cards`.

### 4.3 Turn Mechanics
* **Deal:** 11 cards each and the opening upcard, from the top of the stock. The first dealer of a game is random (`choose_first_dealer`); the deal then passes clockwise. A `GameContext(seed=...)` fixes the first dealer and each round's deal, for repeatable and matched games.
* **Pickup:** `execute_pickup_discard`, or `choose_stock`, which opens the May-I offer **before** the active player draws (`draw_pending_stock_card` gives them the card once the May-I is resolved).
* **May-I:** the offer goes clockwise from the player after the active player back round to them, skipping the discarder of the target card, players who are down, and players who have used 3 May-Is. A caller takes the discard plus the top stock card (`execute_may_i_call`).
* **Stock exhaustion:** the stock is rebuilt from the buried discards straight after the draw that empties it.
* **Discard:** `execute_discard` buries the previous top card unless it was already buried.

### 4.4 Round End and Scoring
* A round ends as soon as a player goes out (no cards left, whether by discarding, placing a card or going down with every card), in a **stalemate** (every player down and the table closed: `is_stalemate`, `table_is_closed`), or at the round cap (`round_cap_reached`).
* `calculate_scores()` adds each player's hand penalty (`hand_penalty`) to their score, or nothing for anyone after a stalemate, records `last_round_result`, and advances `current_round_idx`.
* The game ends after 7 rounds; the lowest total score wins.

### 4.5 Other Interfaces
* `clone()`: a full deep copy (agents use `PlayerView.lookahead()` instead, which hides what they can't see).
* `get_oracle_truth(player_idx)`: the opponents' actual hands as a `(3, 4, 14)` tensor (next player clockwise first; zeros for the missing third opponent in 3-player games). It exists to measure how accurate an agent's beliefs are; agents must not use it to play.

---

## 5. Actions (`actions.py`)
Actions are small read-only records that compare by value and print readably (e.g. `Place 7♠ on the high end of a run`).

| Decision (`state_id`) | Who decides | Legal actions |
| :--- | :--- | :--- |
| `pickup_decision` | Active player | `PickStock()`; `PickDiscard()` when the top discard is available |
| `may_i_decision` | Player being offered the May-I | `CallMayI()`, `Pass()` |
| `go_down_decision` | Active player (only reached when the objective is held) | one `GoDown(melds)` per way to meet the objective, plus `Wait()` |
| `table_play_phase` | Active player (once down) | `Place(suit, rank, destination)` for every Key Card and destination, plus `EndTablePlay()` (the round ends by itself if the last card is placed) |
| `discard_phase` | Active player | `Discard(suit, rank)` for each card in hand |

* `GameContext.legal_actions(player_idx, state_id)` returns the list for a decision. Each card appears once, however many copies are held.
* `GoDown` stores its melds sorted, so the same melds in any order are the same action.

---

## 6. Engines

### 6.1 Turn Flow
Both engines implement the same states. Waiting states (decisions) are marked ★.

```
setup → dealing → start_turn → pickup_decision★
  ├─ PickDiscard ─────────────────────────────┐
  └─ PickStock → may_i_check ⇄ may_i_decision★ ┴→ processing_pickup (stock card drawn here)
processing_pickup
  ├─ already down        → table_play_phase★ ⇄ processing_table_play
  ├─ objective held      → go_down_decision★ → (GoDown) going_down → table_play_phase★
  └─ otherwise / Wait    → discard_phase★
table_play_phase★ → (EndTablePlay) discard_phase★
Going down or placing a card → round_end at once if the hand is empty
discard_phase★ → processing_discard → start_turn, or round_end (hand empty / round cap)
Going down or placing a card → round_end at once on a stalemate
round_end (scores) → dealing, or game_over after round 7
```

* **`engine.py`** uses `python-statemachine` and is the readable reference (`python engine.py` draws the state diagram; needs Graphviz).
* **`fast_engine.py`** implements the same flow by hand for speed and is used by the arena.
* Parity tests play the same games on both and require identical results.

### 6.2 Driving a Game (`EngineDriver`)
Both engines inherit `EngineDriver`:
* `advance()` steps through the states that need no decision (setup, dealing, turn start).
* `decider()` returns `(state_id, player_idx)` for the decision being waited on, or `None` when the game is over.
* `apply(action)` checks the action is in `legal_actions`, plays it, and advances to the next decision. An illegal action raises `ValueError` and changes nothing.

```python
ctx = GameContext(num_players=4)
engine = JoeEngine(ctx)
engine.advance()
while (decision := engine.decider()) is not None:
    state_id, player_idx = decision
    legal = ctx.legal_actions(player_idx, state_id)
    view = PlayerView(ctx, player_idx)
    engine.apply(agents[player_idx].select_action(state_id, view, legal))
```

---

## 7. Agents (`agents.py`)
Every agent implements `select_action(state_id, view, legal)` and returns one of `legal`.

* **`PlayerView`** (`player_view.py`) is all an agent sees: its own hand (`view.me`), and public information. That covers opponents' hand sizes, down status, scores and May-Is used (`OpponentInfo`); the table melds and read-only count tensors; the discard pile; pickup, discard, thrown-back and laid counts; and rules queries such as `is_key_card`.
* **`view.lookahead()`** gives a copy of the game for trying moves. The cards the player can't see (opponents' hands and the stock) are reshuffled among those places, and the copy has its own random generator, so look-ahead can neither read hidden cards nor disturb the real game.

### 7.1 `RandomAgent`
Picks a legal action at random.

### 7.2 `HeuristicAgent` (baseline)
See [`heuristic_agent_theory.md`](heuristic_agent_theory.md) for the full rules and their limits.

Rule-based play meant to resemble a basic human player:
* **Pickup:** take the discard if it fits the table (when down or holding the objective) or helps the objective.
* **May-I:** call if the discard completes another meld towards the objective; from Round 4 on, also if it is useful and the hand has 11 cards or fewer.
* **Go down:** when it leaves 5 or fewer unplaceable cards, otherwise with a probability that rises with time and with opponents' threat. The melds chosen are those leaving the lowest penalty in hand after placing Key Cards (ties at random).
* **Table play:** place every Key Card, preferring runs (chosen at random) to sets.
* **Discard:** holding the objective but not down, throw the card that leaves the fewest cards after going down. Otherwise a decision tree: keep cards in completed melds, and Key Cards once down; while building, discard duplicates first (when only runs are needed), then the card furthest from a meld that can still be finished (judged only from the table and its own hand; a run is kept ahead of a set at the same distance); among those, the highest-penalty card, at random if several tie. It never takes a discard the tree wouldn't keep, and never discards the card it just took.
* **Options (off by default):** `hold_back` sits on a complete objective for a while, hoping to go down and out in one turn; `layoff_tiebreak` keeps, of equal discards, one that may go on a meld an opponent is building.

### 7.3 `ProbabilisticAgent`
Chooses pickups, May-Is, going down and discards by expected value in penalty points. It uses the availability model (`availability.py`) for the chance of completing the objective: every route a card can arrive by, how long the round is likely to last, and every meld the cards could make. It also uses the chance of going out (completing the objective, then shedding deadwood), and each opponent's chance of going out first. Table play is inherited from `HeuristicAgent`. Once every opponent is down, it waits at most `last_up_wait` (3) more circuits before going down. It shares the `HeuristicAgent`'s `hold_back` option. An `objective_first` mode chases the objective before weighing points. See [`probabilistic_agent_theory.md`](probabilistic_agent_theory.md) for the formulas and settings.

### 7.4 `BayesianAgent` (designed, not built)
Work stopped in November 2026: experiments found that awareness of opponents' hands is worth little that an agent can use in play, so the `ProbabilisticAgent` remains the playing agent. See [`bayesian_agent_theory.md`](bayesian_agent_theory.md) for the full design and the results (its Section 8). `agents.py` holds a stub. The design, in outline:
* **Belief tensor** (counting-only version built: `belief_state.py`): suits × ranks × (players + stock + discard pile + table). Each cell is the expected number of copies of a card in that place; each card's copies sum to 2 and each player's layer sums to their hand size.
* **Updates:** opponents' pickups and discards update their layers through per-objective likelihood matrices (52 × 52), followed by rebalancing. The matrices are to be tuned by optimisation.
* **Decisions:** score the 208 possible sets and 44 possible runs by how likely the agent is to complete them, and use that for pickups, discards, May-Is, going down and placing Key Cards (including deciding when to unlock or deny opponents).

### 7.5 Bot Profiles (`bot_profiles.py`)
How the bots play against people, used by the web game and by `compare.py`: `make_bot(cls, temperament, random_seed)` makes a `HeuristicAgent` (Easy) or `ProbabilisticAgent` (Hard), or a class built on either, with `bot_settings(cls, temperament)`.
* **Temperaments** `hasty`, `steady` and `patient` set `hold_back` and how long a hold lasts (a patient Hard bot holds back half as often after [3,3]).
* **Level settings:** the Easy bot plays with `layoff_tiebreak`.

The agent classes' own defaults are the "plain" bots (no holding back, no tie-break), which the arena and the experiments use. The web game chooses each bot's temperament.

---

## 8. Evaluation Arena (`evaluate_arena.py`, `run_arena.py`)
```
uv run python run_arena.py --mode {benchmark,probabilistic} --games 100 --players 4 [--seed 1000]
```
Agent 0 (the challenger) plays against `HeuristicAgent`s over full 7-round games, in parallel across CPU cores. Results are from agent 0's point of view:

| Metric | Meaning |
| :--- | :--- |
| Tournament Win Rate | Games where agent 0 finished with the lowest score (ties count). |
| Round Win Rate | Rounds agent 0 won by going out. |
| Avg Point Diff | Agent 0's final score minus the opponents' average. |
| Avg Turns / Circuits per Round | Round length. |
| Down and Out Wins | Round wins where agent 0 went down and out on the same turn. |
| Strategic Detonations | Rounds another player won straight after agent 0's discard, without discarding themselves, where agent 0 was ahead of the winner when it discarded and lost fewer points than the other losers. |
| Stalemates / Rounds Hit Turn Cap | Rounds ended by a stalemate or by the round cap. |

`TournamentConfig(seed=...)` makes a run repeatable, and `TournamentConfig(log_round_caps=True)` writes the final hands of capped rounds to `round_cap_tracker.log`. `tune_probabilistic.py` sweeps ProbabilisticAgent settings on matched (identically seeded) deals and reports each setting's game-by-game difference from the default and from a `HeuristicAgent`.

### 8.1 Comparing Bots (`compare.py`)
```
uv run python compare.py FILE.py:ClassName [--baseline NAME] [--vs easy|hard] [--games 100] [--seed 1] [--players 4] [--plain] [--workers N]
```
Each seed is played twice, with the bot and with the baseline in seat 0 against the same `--vs` opponents, using fresh agents with fixed random seeds. By default agents are made as in the web game (Section 7.5), each seat's temperament drawn from the deal's seed and shared by the bot and the baseline, so a bot built on either agent must accept those settings in its constructor. `--plain` uses the classes' defaults instead. Bots are named `easy` (`HeuristicAgent`), `hard` (`ProbabilisticAgent`) or `FILE.py:ClassName`; the default baseline is `hard` for a subclass of `ProbabilisticAgent`, otherwise `easy`. It reports points, margin over the opponents' average and win rate, with the paired differences and their 95% intervals; the verdict is on margin. A game stops with `BotError` (naming the deal and decision) if an agent raises, returns an illegal action or changes its hand. See the guide in [`README.md`](README.md).

---

## 9. Testing and Development Practice
* Run the suite with `uv run --group dev pytest`, and lint with `uv run --group dev ruff check .`. The lint does not yet pass: most reports are in the scratch code under `experiments/`, with some in `tests/` and the top-level modules.
* **Rules first:** `tests/test_rules_compliance.py` states each rule from `rules.md` and checks both engines obey it, using public behaviour (legal actions, `apply`, card movement) wherever possible. A rule deviation found before it can be fixed gets a test marked `pytest.mark.xfail(strict=True)`; the fix must remove the marker.
* **Test-driven changes:** write or update the test that describes the intended behaviour before changing the code.
* **Engine parity:** the two engines must play identical games (`tests/test_engine_parity.py`, `tests/test_engine_driver.py`).
* **Behaviour-preserving refactors:** when a change should not alter play, compare fixed-seed full games before and after; they must be identical.
* **Other test files:** `test_actions.py` (action types, legal actions), `test_game_context.py` (state, melds, seeding), `test_joe_engine.py` (individual transitions), `test_player_view.py` (the information boundary), `test_belief_state.py` (belief tensor conservation), `test_availability.py` (availability model), `test_behaviour.py` (behaviour model), `test_open_hand.py` (the experiment's truth belief), `test_agents.py` (agent decisions and maths), `test_evaluate_arena.py` (arena metrics), `test_compare.py` (bot comparison), `test_bot_profiles.py` (bot settings), plus `test_cards.py`, `test_player.py`, `test_config.py`. Shared helpers (`ctx_with_hand`, `put_set`, `put_run`, `check_meld_records`, `verify_mass_integrity`) live in `tests/test_utils.py`.
* **The game depends on this code:** keep the engine deterministic for a given random seed (matched games and game replays rely on it), and express new decisions as action types, which the game server sends to its client. Check JoeGame's tests after changing `GameContext`, the actions, `PlayerView` or `bot_profiles.py`.
