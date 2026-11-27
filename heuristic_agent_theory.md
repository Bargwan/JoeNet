# HeuristicAgent: Rules of Thumb

The `HeuristicAgent` (in `agents.py`) is the rule-based baseline, meant to play like a basic human player. It uses no probabilities: each decision is a short list of rules that look at the agent's own hand and the table. It is the opponent every other agent is measured against, and the `ProbabilisticAgent` inherits from it and uses its table-play and meld-choice rules.

Like every agent, it sees only a `PlayerView`: its own hand plus public information.

---

## 1. Building blocks

| Helper | What it answers |
| :--- | :--- |
| `_get_objective_progress(hand)` | How many of the round objective's melds the hand completes right now (0 up to the number of melds, e.g. 0–3 for [3,3,4]). |
| `_advances_objective(card)` | Would adding this card raise that progress? (False if the objective is already met.) |
| `_breaks_objective(card)` | Would removing this card lower that progress? |
| `_is_useful_pickup(card)` | Is the card *near* a meld the hand still needs (see below)? |
| `_still_needed()` | Whether the hand still lacks the objective's sets, and its runs ("needs sets", "needs runs"). |
| `_meld_level(card)` | How close the card is to its nearest meld that can still be finished (see Discard). |
| `_live_cards()` | Copies of each card not visibly gone (on the table or in the hand). |
| `_choose_discard()` | The discard decision tree (Section 2); `_discard_options()` lists the cards it would pick between. |
| `_calculate_projected_deadwood()` | How many cards (not points) would stay in hand after going down and placing every Key Card. |
| `_choose_go_down(options)` | Which legal way of going down leaves the fewest penalty points. |

"Needs sets" means the objective includes sets and the hand doesn't hold them yet; likewise "needs runs".

### Useful pickup
A card is useful if:
* **Needs sets:** the hand holds a card of the same rank.
* **Needs runs:** the hand holds a card of the same suit within 2 ranks (the Ace sits next to both 2 and King).
* **Needs both:** if the objective has at least as many runs as sets, only run usefulness counts; otherwise either.
* **Needs only runs:** an exact duplicate of a card already held is never useful.
* **Never** a card the discard tree wouldn't keep, i.e. one that would be among the candidates for the discard. Taking it would gain nothing, and could pass the same card round the table for the rest of the round.

---

## 2. Decisions

### Pickup
1. **Holding the objective but not down:** take the discard if it is a Key Card.
2. **Down:** take the discard only if it is a Key Card.
3. **Not down:** take it if it advances the objective, or if it is a useful pickup.
4. Otherwise draw from the stock.

### May-I
1. Call if the discard advances the objective.
2. From Round 4 (three sets) on, also call if it is a useful pickup and the hand has 11 cards or fewer.
3. Otherwise pass.

### Going down
1. If going down leaves 5 or fewer cards that can't be placed: go down.
2. Otherwise go down with probability
$$\max\Big(0.5,\ \frac{\text{circuit}}{8 + \text{round index}},\ \max_{\text{down opponents}} (1 - 0.1 \times \text{cards held})\Big), \text{ capped at } 1$$
   so it is at least a coin flip, rises as the round drags on, and rises sharply once a down opponent is close to going out.
   **Holding back** (`hold_back`, default 0; the ProbabilisticAgent has it too, ahead of its own go-down choice). A bluff, played as a mixed strategy so it can't be read. Each round the agent holds back with chance `hold_back`, and if so it draws a patience (2–6 circuits from first holding the objective) and a threat limit (2–5 cards). While holding back it doesn't go down unless it can go down and out at once (at most one card left after laying and placing), until its patience runs out or a down opponent holds no more than the threat limit; once it gives up, it decides as usual. Holding back keeps a player who waits to go down and out in one turn from being safe, since anyone with a full hand may be holding the objective already. `hold_back` is one chance for every round or a sequence of one per round.

   **What it costs, round by round** (4,000 matched deals, seat 0 holding back every round against three `HeuristicAgent`s; points per round relative to the table, against never holding; positive is worse):

   | Wait | [3,3] | [3,4] | [4,4] | [3,3,3] | [3,3,4] | [3,4,4] | [4,4,4] |
   | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
   | 1 circuit | 0.0 | +0.2 | +1.1 | +2.7 | +0.9 | +1.0 | +4.6 |
   | 2 | 0.0 | +0.8 | +2.2 | +4.5 | +2.1 | +2.6 | +6.1 |
   | 3 | +0.1 | +0.8 | +3.7 | +6.2 | +1.8 | +3.7 | +7.7 |
   | 4 | +0.3 | +1.8 | +4.4 | +7.1 | +2.0 | +5.4 | +8.5 |
   | 2–6 (adopted) | +0.4 | +1.1 | +4.6 | +6.5 | +1.8 | +4.1 | +8.4 |
   | ± | 0.2 | 0.6 | 0.8 | 1.0 | 1.2 | 1.3 | 1.4 |

   The `ProbabilisticAgent` (600 deals, 2–6 circuits) *gains* in [3,3] (−1.7 ± 0.4, round wins 142 → 181) and loses 1.6–4.0 elsewhere. A wait rarely ends in going down and out (1–8% of held rounds). Most end when patience runs out or a down opponent nears going out, and the agent then goes down late: in [3,3] that costs nothing, while in the runs rounds it loses round wins ([4,4,4]: 52% → 37%). Being caught holding the whole hand is rare but costs about 100 points relative to the table; it is commonest in [4,4,4] (11% of held rounds) and [3,3,3] (7%), where it makes up most of the cost.

   **Exploitability.** A `HeuristicAgent` that waits like a person (sitting on its objective while no opponent is down, going down once one is or once it can go down and out) loses 17.7 ± 2.2 points per game against agents that never hold back, so their predictability is not a profitable exploit at this level of play. Holding back still deters it: the waiter's loss rises to 28.3 at `hold_back` 0.3, 32.8 at 0.6 and 52.3 at 1.0.
3. **Which melds:** when several ways of going down are legal, it tries each on a look-ahead copy, places every Key Card, and picks the one leaving the lowest penalty points (ties at random).

### Table play
Place every Key Card, one per decision. Prefer runs (a random run end) over sets, because extending runs tends to end rounds sooner. End table play when nothing can be placed.

### Discard
`_choose_discard` follows this tree:

```mermaid
flowchart TD
    A{"Down already?"}
    A -- yes --> A1["Discard the highest-penalty card<br/>(every Key Card was placed during table play)"]
    A -- no --> B["Set aside cards that would break<br/>a completed meld of the objective"]
    B --> C{"Holding the whole objective?"}
    C -- yes --> C1["Set aside Key Cards"]
    C1 --> C2["Discard the highest-penalty remaining card"]
    C -- no --> D{"Only runs still needed,<br/>and holding a duplicate?"}
    D -- yes --> D1["Discard a duplicate<br/>(the highest-penalty one)"]
    D -- no --> E{"Meld level of each card"}
    E --> E1["Discard from the lowest level:<br/>1. isolated<br/>2. run needing 2 more<br/>3. set needing 1 more<br/>4. run needing 1 more"]
```

* **Every leaf:** among the cards it leaves, discard the highest-penalty card; if several share that penalty, pick one at random.
* **Never the card just taken** from the discard pile this turn, unless it is the only card left (going out). The rules allow it, but a person wouldn't do it.
* **"Set aside"** means the card is discarded only if nothing else is left.
* **Meld level** (`_meld_level`): how many more cards the card's nearest meld needs. Only melds the card shares with another card in hand count:
  * **Set** (if sets are still needed): a pair or more of this rank.
  * **Run** (if runs are still needed): a 4-card run holding at least two of its cards, this one included (Ace low or high).

  A card in no such meld is **isolated**. At the same distance, a run is kept ahead of a set.
* **Only melds that can still be finished count:** every missing card must have a **live** copy, i.e. one not on the table or in the agent's own hand (`_live_cards`). This is only what a player can see at a glance: like a person, the agent doesn't remember buried discards or what opponents picked up.
* **Example of "completed meld":** with [3,3,4] and one set held, that set is protected while the rest is built.

In code, each card gets a priority (protected, Key Card, not a duplicate, meld level, −penalty). These are compared in that order; the cards with the lowest priority are the candidates (`_discard_options`), and one is picked at random.

**Notes:**
* Key Cards play no part while building, so the agent may discard a duplicate that a down opponent can pick up and place.
* **History:** this replaced a single "synergy score" (10000 for protected cards, 2000 for Key Cards (4000 if the next player was down with 2 or fewer cards), −500 for duplicates, neighbour counts, minus the penalty divided by 100). The tree makes the same choices. Over 300 matched four-player games, 298 played identically; the other 2 differed only because the old score let the penalty tie-break (at most 0.2) mix with the random amount after circuit 15. The 4000 never changed a decision. In those 300 games, 243 had at least one round run past circuit 15, so the random amount is active in most games.
* **Live melds** (added after the tree, while discards still used a neighbour count): counting only neighbours whose meld can still be finished made no measurable difference. Over 800 matched four-player games (seeds 30000–30799), a live-neighbour agent in seat 0 against three of the previous agents changed its point difference by −1.7 ± 4.2. With all four players using it, rounds were the same length (11.9 circuits on average; 23% of rounds past circuit 15, under 1% past 30; none reached the cap). Two copies of every card mean a needed card is rarely dead, so the rule seldom changes a discard. Long rounds are not caused by players waiting for dead cards.
* **Meld levels** (replaced the neighbour count, which added +9 per same-rank card and +10 per same-suit card within 2 ranks, plus a random ±40 after circuit 15). Tested on 1,600 matched deals (seeds 32000–33599), one agent in seat 0 against three of the previous agents. Point difference against the previous agent in the same seat (lower is better):

  | Choice among the lowest-level cards | vs previous agent | Seat-0 game win |
  | :--- | :--- | :--- |
  | Previous agent | 0 | 26.9% |
  | **Highest penalty, then random (adopted)** | **−28.1 ± 8.2** | **32.8%** |
  | Random, ignoring penalty | +15.7 ± 9.0 | 24.8% |

  Discarding the most expensive of several equally useless cards is worth about 40 points per game; randomness by itself costs nothing. When all four players used the new tree without the pickup check (see Useful pickup), 25 of 11,200 rounds hit the 100-circuit cap: every player kept taking the same Ace and discarding it again. That loop is what the old random amount had been breaking. A first pickup check (refuse a card only if it would certainly be discarded) removed the cap rounds but still allowed a card to be taken and discarded in about 1 turn in 100.
* **Never take and discard the same card** (current): the pickup check refuses any card that would be a discard candidate, and the discard never returns the card just taken. Over 300 four-player games, take-then-discard turns fell from 2,676 (neighbour count) and 960 (first meld-level version) to 1, a forced case where it was the last card and discarding it went out. On 1,600 matched deals it scored −31.2 ± 8.1 points per game against the neighbour-count agent (33.2% game win against 26.9%), and −6.2 ± 6.9 against the first meld-level version. With all four players using it, rounds averaged 11.0 circuits (15% past circuit 15, none past 30).
* **Visible cards only** (current): buried discards were dropped from the live check, because a person can't remember them. On 1,600 matched deals this cost +4.9 ± 4.9 points per game (borderline). Round lengths were unchanged (11.0 circuits) and no round reached the cap.

---

## 3. Character and limits

* **Greedy builder:** it takes anything that helps its own objective and never reasons about opponents' hands. It only avoids discarding Key Cards once it holds the objective.
* **No memory:** it ignores what opponents picked up or discarded.
* **Dead cards:** when discarding, it ignores melds that visibly can't be finished, because the cards needed are on the table or in its own hand. Like a person, it doesn't remember buried discards or opponents' pickups, so it may keep waiting for a card that is buried or held by an opponent. Its pickup and May-I proximity rule doesn't check this, but it won't take a card it wouldn't keep.
* **Quick to go down:** half the time or more, even with a lot of deadwood, so it often unlocks the table for others.
* **Counts cards, not points,** when judging deadwood (the 5-card rule), so it will go down holding a few Aces.
* **Random elements** (discard ties, meld ties, run ends, the go-down coin flip) come from its own seeded generator, so matched-deal experiments are repeatable.

These traits matter for tuning: every result for the `ProbabilisticAgent` is measured against this opponent, so settings that exploit its habits (for example, its readiness to go down early) may not carry over to stronger or human opponents.
