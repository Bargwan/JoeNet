# BayesianAgent: Design (planned)

The `BayesianAgent` will extend the `ProbabilisticAgent` by replacing its assumption that **every unseen card is equally likely to be anywhere** with a belief about **where each card is**, updated from what opponents do. It is not implemented yet; `agents.py` holds a stub whose docstring summarises this design.

Status of each part:
* **Agreed:** the owner's design (Sections 1–3), the approach in Section 4 and the staged plan in Section 5.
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

## 4. One decision method, three beliefs (agreed)

### The question
The `ProbabilisticAgent` and the `BayesianAgent` share one hoped-for advantage over the `HeuristicAgent`: awareness of the rest of the game (opponents' hands, the stock and the discard pile). The question behind both is **what that awareness is worth**. Does knowing what opponents hold, target and are likely to discard, and what is left in the stock, translate into better play? Or is focusing on your own hand about as good?

The experiments so far don't answer it. The `ProbabilisticAgent`'s only extra insight is counting, and counting with unseen cards spread evenly changes no odds (Section 5, stage 1). Its edge comes from weighing options by EV, not from knowing where cards are. One hint points towards "own hand": objective-first mode, which looks only at its own hand, nearly matched the best EV setting (`probabilistic_agent_theory.md`, Section 6).

### The method
An agent gains from information only if its decision method can use it. The `ProbabilisticAgent`'s odds model assumes every unseen card might be drawn, so even perfect knowledge of opponents' hands would barely help it. The missing piece is the **availability model** (Section 3, *Hand potential*): how likely the agent is to get each card it needs, given where that card is.

| Where the card is | Availability |
| :--- | :--- |
| In the agent's hand | Certain |
| On the table | Gone |
| Buried in the discard pile | Locked until the stock is rebuilt |
| In the stock | Drawable |
| In an opponent's hand | Only if they discard it, which depends on what they are targeting |
| Discarded by anyone | May be intercepted first, by a player whose target it fits |

The availability model works out $p_{win}$ **inside the existing EV formula** (`probabilistic_agent_theory.md`, Section 3), replacing the "draw from all unseen cards" odds. Everything already built and tuned carries over: the shared go-down calculation, the pickup, the threat.

### Three beliefs
The same agent is run with three beliefs about where the cards are:

| Belief | Agent | What it knows |
| :--- | :--- | :--- |
| Counting only (`BeliefState` today) | `ProbabilisticAgent` | What is visible |
| Inferred from opponents' pickups and discards | `BayesianAgent` | Estimates of opponents' hands and targets |
| The truth | `OpenHandAgent` | Every opponent's hand and the stock's contents, but not the stock's order |

The gaps between them answer the question:
* **OpenHand − counting:** the most that awareness can be worth with this decision method. If it is small, focusing on your own hand is close to optimal and inference can't add much.
* **Bayesian − counting:** how much of that the inference captures.
* **OpenHand − Bayesian:** what better inference could still gain, and so how much effort the likelihood matrices deserve.

The `BayesianAgent` is expected to beat the `ProbabilisticAgent`, and with this design any difference is due to the belief alone.

### Calibration of today's odds (stage 2, first step)
400 games (seeds 60000–60399), a `ProbabilisticAgent` (horizon 25) against three `HeuristicAgent`s. At the start of each of its turns, while it didn't yet hold the objective, its $p_{win}$ was logged (25,472 predictions). Each was compared with whether it went on to hold the objective that round.

| | Average predicted $p_{win}$ | Actually completed | AUC |
| :--- | :--- | :--- | :--- |
| Honest horizon (10.9 circuits) | 8.5% | 53% | 0.75 |
| Tuned horizon (25) | 31.6% | 53% | 0.74 |

* **Far too pessimistic.** At the honest horizon, hands given under 1% completed 32% of the time.
* **The horizon only rescales.** It can't fix the shape of the error. At horizon 25 the odds are too low in the middle (predicted 15%, actual 57%) and too high at the top (predicted 94%, actual 70%), because the round may end before the agent finishes. Both horizons rank hands equally well (AUC: the chance a hand that completed was rated above one that didn't).
* **Where the cards come from.** These are the cards gained after the deal and later laid when going down:

  | Route | Share of those cards | Laid per card taken |
  | :--- | :--- | :--- |
  | Stock draw | 43% | 12% |
  | Upstream discard | 30% | 32% |
  | May-I discard | 21% | 61% |
  | May-I's stock card | 6% | 19% |

  Discards supplied over half of them, and today's model counts only the stock. The horizon has been standing in for the discard routes.

### The availability model (proposed formulas)

**Notation**
* $c$: one card the agent needs (suit and rank). $a(c)$: its copies the agent could still get (unseen, or the top discard).
* $e_\ell(c)$: the belief tensor's expected copies of $c$ in layer $\ell$ (an opponent $j$, or the stock). $h_j$: opponent $j$'s hand size. $S$: the stock size.
* $k$: how many more turns the agent gets before the round ends. $M$: May-Is it has left this round (0 once down).

**1. How long the round lasts.** $P(k)$, the chance the agent gets exactly $k$ more turns, is read from a table measured from simulated games, by round and circuits already played (and later by how many opponents are down). This replaces the horizon: there is no optimism setting.

**2. Chances per turn.** In each turn, the agent gets a chance at $c$ from four routes:

* **Upstream discard.** The upstream player $u$ discards one of their $h_u + 1$ cards (hand plus draw). The chance it is $c$:
$$q_{up}(c) = \frac{w_u(c)}{\sum_{c'} w_u(c')}, \qquad w_j(c) = \big(e_j(c) + \tfrac{e_{stock}(c)}{S}\big)\,\kappa_j(c)$$
$\kappa_j(c)$ is how disposable $c$ is to opponent $j$ (Section 4, *Three beliefs*). Counting-only: $\kappa = 1$, so the discard is a random unseen card. Truth: near 0 if $c$ fits $j$'s partial melds, otherwise 1. Inferred: in between. The agent is the active player for this discard, so no one can intercept it.
* **Stock draw.** Taken when the upstream discard isn't wanted:
$$q_{stock}(c) = \Big(1 - \sum_{c' \text{ needed}} q_{up}(c')\Big)\,\frac{e_{stock}(c)}{S}$$
With the truth belief, $e_{stock}$ is exact but the order is unknown, so the formula is the same.
* **May-I discard**, from each other opponent $j$ (whose discard the agent doesn't receive as the active player). Only while $M > 0$:
$$q_{may}(c) = \sum_{j \ne u} q_j(c)\,(1 - \alpha_{j+1}(c)) \prod_{m \text{ before the agent}} (1 - \beta_m(c))$$
$q_j(c)$: as $q_{up}$, for opponent $j$. $\alpha_{j+1}(c)$: the chance the active player (the one after $j$) takes it. $\beta_m(c)$: the chance a player ahead of the agent in the May-I queue calls for it. Counting-only: $\alpha$, $\beta$ are the measured average rates. Truth or inferred: higher if $c$ fits that player's melds.
* **The May-I's stock card.** Each May-I also draws a blind stock card, which may be one the agent needs: one more stock chance, $e_{stock}(c)/S$, for each expected May-I.

$$q(c) = q_{up}(c) + q_{stock}(c) + q_{may}(c) + q_{may\,stock}(c)$$

**3. Over $k$ turns.** Each copy of $c$ is taken to arrive independently, with
$$\pi_k(c) = 1 - \exp\!\Big(-\frac{k\,q(c)}{a(c)}\Big)$$
per copy (a Poisson approximation: chances are small and spread over many turns).
* **Run:** every missing card: $P_k(\text{run}) = \prod_{c\ \text{missing}} \big(1 - (1 - \pi_k(c))^{a(c)}\big)$.
* **Set:** at least $d$ more copies of the rank, from the copies in every suit (exact, by summing over which copies arrive).
* **Turn budget:** the agent gains at most one card per turn plus one per May-I, so if the objective's melds need more than $k + M$ cards in total, $P_k = 0$.

**4. The chance of completing the objective.** The objective's melds share the same $k$, so:
$$p_{win} = \sum_k P(k) \prod_{\text{chosen melds}} P_k(\text{meld})$$
The melds are chosen greedily as today (`probabilistic_agent_theory.md`, Section 2.4). The rest of the EV formula is unchanged.

**Parameters**, all measured from simulated games for the counting-only version:
* the round-length table $P(k)$;
* $\alpha$: how often an active player takes the top discard;
* $\beta$: how often an eligible player calls May-I;
* how often the agent itself calls May-I (for the May-I stock card).

**What it replaces:** the horizon (`expected_horizon_3p/4p`, `min_horizon`), and the May-I's "+1 draw" offset (the extra card is now the May-I's own stock card).

**Tests before it is kept:**
1. **Calibration:** run the check above. Predicted $p_{win}$ should match the actual rate in every band without any optimism setting, and its AUC should beat 0.75.
2. **Play:** matched deals against the current `ProbabilisticAgent` (horizon 25).

**Known simplifications:**
* the chances per turn are treated as fixed for the rest of the round;
* the stock is never rebuilt;
* cards count as independent (apart from the turn budget);
* the meld choice stays greedy.

### Rules for the experiments
* **The truth view is for experiments only.** It needs a privileged view of the game that no agent in a real game (the planned Godot game) may use.
* **The stock's order stays unknown.** An agent that also knew it would set an absolute ceiling, but no inference could reach it, so it says little about what the `BayesianAgent` could achieve.
* **Tune each version's horizon before comparing.** The horizon (`probabilistic_agent_theory.md`, Section 2.1) is an optimism dial that absorbs the odds model's errors, and better information changes how much optimism pays.
* **The tuned horizon is also a check.** Today's best horizon (25 circuits) is more than double the real average round (10.9), most likely because the odds model ignores the agent's other chances of getting a card (discards it could take, May-Is). The availability model counts those directly, so if it is right, the best horizon should fall back towards the real number of turns left.
* **Opponents shape the answer.** All of this is measured against `HeuristicAgent`s, which play like people (Section 6), so information may be worth more or less against other opponents.

---

## 5. Staged plan (agreed)

1. **Counting-only `BeliefState`** (done: `belief_state.py`): the belief tensor and conservation rules, built from what has been seen, with no likelihood step. Unseen cards are spread over the opponents' unknown cards and the stock, in proportion to how many unseen cards each holds. This satisfies both conservation rules exactly, so no rebalancing is needed yet. Both rules are checked at every decision of simulated games (`tests/test_belief_state.py`). The `ProbabilisticAgent` now reads its unseen cards and opponents' known cards from it, and plays exactly as before.

   **It doesn't change any probability, by design.** With unseen cards spread evenly, the stock is a random selection of the unseen cards, so drawing from the stock has exactly the same odds as drawing from all unseen cards. The only exceptions are stock rebuilds: a player who remembers the buried discards knows what a rebuilt stock contains. That needs the event log in stage 4.

   It is recomputed from the `PlayerView` at each decision.
2. **Availability model** (Section 4): $p_{win}$ from where each needed card is, inside the EV formula. Run with the counting-only belief, it becomes the `ProbabilisticAgent`; it is measured against the current one on matched deals, with the horizon re-tuned.
3. **Truth view and `OpenHandAgent`:** a privileged, experiment-only view that fills the belief tensor with the real hands and the stock's contents. Measuring it against stage 2 gives the most that awareness can be worth. **Decision point:** if the gap is small, stop here rather than build the inference.
4. **Likelihood updates (`BayesianAgent`):** a public event log in the game (who picked up or discarded what, and when), the likelihood matrices from Section 2, first measured from games, then tuned, and rebalancing. Measured against stages 2 and 3.
5. **New decisions:** threat from each opponent's layer, and defensive table play (Section 3, *Placing Key Cards*).

---

## 6. Lessons from the ProbabilisticAgent (proposed constraints)

* **More accurate is not automatically better.** Two "more correct" maths fixes made the `ProbabilisticAgent` more cautious and cost 9–12 points per game (`probabilistic_agent_theory.md`, Section 6). Each Bayesian step should be tested by itself on matched deals, as an on/off setting, before it is kept.
* **Opponent threat needs care.** A down opponent's remaining cards are, by construction, not currently placeable. Their belief layer should reflect this. That is better than the current approach of treating them as random unseen cards.
* **Optimism pays against these opponents.** The best `ProbabilisticAgent` assumes rounds last about 25 circuits, more than double the real average. The BayesianAgent's hand potential may need a similar optimism setting.
* **People rarely play defensively** (the owner's experience). They seldom decide winning is hopeless and start shedding high-value cards; the main exception is wariness of collecting Aces for a set objective that hasn't come together after several turns. This agrees with the experiments: every change that made the `ProbabilisticAgent` more defensive cost points. Two consequences:
  * **Inference:** opponents who keep building keep pointing at the same target all round, so their pickups and discards should reveal it, and the likelihoods can assume they are still chasing it.
  * **Defence:** the EV agents need not play like people, only score well, so they should defend only where measurement shows it pays. The `OpenHandAgent` will show whether defending pays even with perfect knowledge.
* **The opponents shape the results.** Every result so far is against `HeuristicAgent`s (`heuristic_agent_theory.md`). Likelihood matrices learned from their games describe *their* habits, so the agent should also be tested against `ProbabilisticAgent`s and, eventually, people.

---

## 7. Open questions

1. **Likelihood matrices:**
   * should there be one per round objective (7 matrices), or one per kind of objective (sets only, runs only, mixed)?
   * should they also depend on the round's progress (early pickups are speculative, late ones targeted)?
2. **Opponents who are down:** their pickups are Key Cards for the table, not meld-building. Should their updates use a separate, simpler rule?
3. **Discard pile layer:** it is known exactly. Keep it as a layer for uniformity, or treat it as part of the "known" mask?
4. **Hand potential vs EV:** resolved (Section 4). The hand potential (the availability model) works out $p_{win}$ inside the `ProbabilisticAgent`'s EV formula, so the two agents differ only in their belief and can be compared directly.
