# BayesianAgent: Design (planned)

The `BayesianAgent` will extend the `ProbabilisticAgent` by replacing its assumption that **every unseen card is equally likely to be anywhere** with a belief about **where each card is**, updated from what opponents do. It is not implemented yet; `agents.py` holds a stub whose docstring summarises this design.

Status of each part:
* **Agreed:** the owner's design (Sections 1–4).
* **Proposed:** Claude's suggestions, to be agreed before building.

---

## 1. The belief tensor

A tensor of **4 suits × 13 ranks × (N players + 3)** layers:

| Layer | Holds | Known exactly? |
| :--- | :--- | :--- |
| One per player | That player's hand | Own hand: yes. Opponents: no. |
| Stock | Cards still to be drawn | No |
| Discard pile | Cards discarded and not picked up | Yes (every discard was seen face up) |
| Table melds | Cards in melds on the table | Yes |

Each cell is the **expected number of copies** (0 to 2) of that card in that place.

**Two conservation rules hold at all times:**
1. **Each card's copies sum to 2** across all layers (a double deck).
2. **Each layer sums to its known card count:** every hand size, the stock size, the discard pile and the table are public.

---

## 2. Updates (agreed)

### After the deal
Before looking at its own cards, the agent knows only that each player received 11 cards drawn without replacement from 104. Every unknown cell starts at $2 \times \frac{\text{layer size}}{104}$, e.g. $2 \times 11/104 \approx 0.21$ per opponent.

### Exact observations
* **Own hand:** each card held is fixed at 0, 1 or 2, and the uncertainty about it in the other layers is removed.
* **Top discard, discards, table melds:** fixed as they are seen.

The other layers are then rebalanced (Section 2.4).

### An opponent picks up the discard (or calls May-I)
1. The card itself moves to their layer (certain).
2. **The inference:** the pickup suggests they hold related cards. With an objective of two sets, picking up a 6♠ makes it likely they already hold a 6. A **likelihood matrix for the round's objective** (52 × 52: $P(\text{other card in hand} \mid \text{player picked up this card})$) raises the belief in related cards in their layer.
3. For a May-I, the blind penalty card moves one card's worth of belief from the stock layer to theirs.

### An opponent discards
The card leaves their layer (certain). The same likelihood used the other way lowers the belief in related cards: an opponent rarely discards a card that fits what they are building.

### Rebalancing
After every update, all layers are adjusted so that both conservation rules hold again.

**Proposed:** iterative proportional fitting (alternately rescale each card's row to sum to 2, then each layer to its size, until both hold). It is standard, fast for this size, and converges whenever a solution exists. Known cells stay fixed.

### Tuning
The likelihood matrices are tuned later by optimisation.

**Proposed starting point:** measure them directly from simulated games. Log what each player held whenever they picked up or discarded a card, per objective. That gives a data-driven first estimate, which optimisation then refines.

---

## 3. Decisions (agreed outline)

### Hand potential
For the round's objective, score every possible meld the agent could build:
* **208 distinct 3-card sets:** 13 ranks × 16 suit combinations (3 suits from 4, at most 2 of one suit).
* **44 distinct 4-card runs:** 4 suits × 11 windows (Ace low or high).

Each meld's score is how likely the agent is to complete it, given where each card it needs probably is:

| Where the card is | Availability |
| :--- | :--- |
| In the agent's hand | Certain (1) |
| In a table meld | Gone |
| Buried in the discard pile | Locked until the stock is rebuilt (rare) |
| Probably in the stock | Drawable |
| Probably in an opponent's hand | Unlikely, especially if it fits a meld an upstream opponent is building |

The **hand potential** combines the best melds that together cover the objective.

### Pickup
Take the discard if it raises the hand potential more than the **average card left in the stock** would.

### Discard
The same in reverse: discard the card whose loss lowers the potential least.

### May-I
As for pickup, but counting the blind penalty card, and requiring a larger gain.

### Going down
Weigh the opponents' estimated progress towards the objective (from their layers) and, for opponents already down, their deadwood.

### Placing Key Cards
Avoid placing a card that unlocks an opponent's hand. In special cases, deliberately unlock one opponent to make another bust.

---

## 4. Staged plan (agreed)

1. **Counting-only `BeliefState`** (done: `belief_state.py`): the belief tensor and conservation rules, built from what has been seen, with no likelihood step. Unseen cards are spread over the opponents' unknown cards and the stock, in proportion to how many unseen cards each holds. This satisfies both conservation rules exactly, so no rebalancing is needed yet. Both rules are checked at every decision of simulated games (`tests/test_belief_state.py`). The `ProbabilisticAgent` now reads its unseen cards and opponents' known cards from it, and plays exactly as before.

   **It doesn't change any probability, by design.** With unseen cards spread evenly, the stock is a random selection of the unseen cards, so drawing from the stock has exactly the same odds as drawing from all unseen cards. The only exceptions are stock rebuilds: a player who remembers the buried discards knows what a rebuilt stock contains. That needs the event log below. The gains come from step 2. This version is the baseline that shows what step 2 adds.

   It is recomputed from the `PlayerView` at each decision. Step 2 needs the order of events (who picked up or discarded what, and when), so it will add a public event log to the game and update the tensor event by event.
2. **Likelihood updates:** the matrices from Section 2, first measured from games, then tuned.
3. **New decisions:** hand potential, threat from each opponent's layer, and defensive table play.

---

## 5. Lessons from the ProbabilisticAgent (proposed constraints)

* **More accurate is not automatically better.** Two "more correct" maths fixes made the `ProbabilisticAgent` more cautious and cost 9–12 points per game (`probabilistic_agent_theory.md`, Section 6). Each Bayesian step should be tested by itself on matched deals, as an on/off setting, before it is kept.
* **Opponent threat needs care.** A down opponent's remaining cards are, by construction, not currently placeable. Their belief layer should reflect this. That is better than the current approach of treating them as random unseen cards.
* **Optimism pays against these opponents.** The best `ProbabilisticAgent` assumes rounds last about 25 circuits, more than double the real average. The BayesianAgent's hand potential may need a similar optimism setting.
* **The opponents shape the results.** Every result so far is against `HeuristicAgent`s (`heuristic_agent_theory.md`). Likelihood matrices learned from their games describe *their* habits, so the agent should also be tested against `ProbabilisticAgent`s and, eventually, people.

---

## 6. Open questions

1. **Likelihood matrices:**
   * should there be one per round objective (7 matrices), or one per kind of objective (sets only, runs only, mixed)?
   * should they also depend on the round's progress (early pickups are speculative, late ones targeted)?
2. **Opponents who are down:** their pickups are Key Cards for the table, not meld-building. Should their updates use a separate, simpler rule?
3. **Discard pile layer:** it is known exactly. Keep it as a layer for uniformity, or treat it as part of the "known" mask?
4. **Hand potential vs EV:** should the BayesianAgent keep the `ProbabilisticAgent`'s EV formula, reading probabilities from the belief tensor? Or should it switch to the hand-potential comparison described above? The first lets the two agents be compared directly; the second is the design as described.
