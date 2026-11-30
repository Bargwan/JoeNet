# BayesianAgent: Design (not built)

The `BayesianAgent` was designed to extend the `ProbabilisticAgent` by replacing its assumption that **every unseen card is equally likely to be anywhere** with a belief about **where each card is**, updated from what opponents do. It is not implemented; `agents.py` holds a stub whose docstring summarises this design. The design sections below are written as it was to be built.

**Outcome (November 2026): not built.** The experiments in Section 8 found that awareness of opponents' hands is worth little that an agent can use in play, so work stopped at the decision point in Section 5 and the `ProbabilisticAgent` remains the playing agent.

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

The other layers are then rebalanced (see *Rebalancing* below).

### An opponent picks up the discard (or calls May-I)
1. The card itself moves to their layer (certain).
2. **The inference:** the pickup suggests they hold related cards. With an objective of two sets, picking up a 6♠ makes it likely they already hold a 6. A **likelihood matrix** for the kind of objective (52 × 52: $P(\text{other card in hand} \mid \text{player picked up this card})$, see *Likelihood matrices* below) raises the belief in related cards in their layer.
3. For a May-I, the blind penalty card moves one card's worth of belief from the stock layer to theirs.

### An opponent discards
The card leaves their layer (certain). The same likelihood used the other way lowers the belief in related cards: an opponent rarely discards a card that fits what they are building.

### Likelihood matrices (agreed)
**One set per kind of objective** (owner's design):

| Kind | Rounds |
| :--- | :--- |
| Sets only | 1 (2 sets), 4 (3 sets) |
| Runs only | 3 (2 runs), 7 (3 runs) |
| Sets and runs | 2, 5, 6 |

Each kind has a matrix for a pickup or May-I, and one for a discard (the inverse: it lowers related cards rather than raising them). Within a kind, the number of melds needed may need one extra parameter: a player chasing three sets keeps pairs longer than one chasing two.

**Built from a few parameters.** Every pair of cards $c$, $c'$ is related in only a few ways, which repeat across the 52 × 52 cells:

| How $c'$ relates to the card $c$ picked up (or discarded) | Parameter |
| :--- | :--- |
| Same rank | set link |
| Same suit, 1 rank apart (the Ace is next to both the 2 and the King) | run link, distance 1 |
| Same suit, 2 apart | run link, distance 2 |
| Same suit, 3 apart | run link, distance 3 |
| Anything else | baseline |

So each matrix has about 5 parameters rather than 2,704 cells.

**Penalty value: picking up to shed points.** Another explanation for picking up a low card (2–7, 5 points) is swapping out a costlier card, not building a meld. Each pickup is therefore a mixture of the two explanations:
$$P(c' \mid \text{picked up } c) = \big(1 - s(c)\big)\,\text{related}(c, c') + s(c)\,\text{baseline}$$
$s(c)$ is the chance the pickup was a points swap: higher for 2–7, low for 8–King, near zero for an Ace (15 points). Discards mirror it: dumping a King or an Ace may just shed points and says less about a player's melds than dumping a 3, which they would normally keep unless it was useless to them. That adds 2–3 parameters per kind.

**Tuning, in two stages:**
1. **The belief itself (fast).** In simulated games every opponent's real hand is known, so a parameter setting can be scored by how much probability the belief gives to the cards opponents actually hold (log-likelihood). Each candidate needs only a replay of recorded games, not new games, so an optimiser (a genetic algorithm, CMA-ES) or plain counting is cheap here. Counting what players held when they picked up or discarded each card gives the first estimate.
2. **Play (slow), with a few parameters only.** Each evaluation needs about 800 matched deals to see a 10-point difference, so a full genetic algorithm on play (20 candidates × 20 generations) would take about 35 hours on the current machine. Only the parameters that matter most are fine-tuned this way.

The `OpenHandAgent` (Section 4) shows how much play could gain from a perfect belief, and so how much better tuning can still be worth. The tuned belief also feeds the availability model directly: an opponent's expected copies of each card ($e_j$) and how likely they are to let a card go ($\kappa_j$).

### One behaviour model, two directions (agreed)
The likelihood matrices are a **model of behaviour**, not of card location: how likely a player holding certain cards is to discard or take each card. Used backwards, they update the belief from what opponents do; used forwards, they predict what opponents will do, which the availability model needs.

**Link score.** For card $c$ and a hand layer $h_j$ (exact counts, or expected copies in an inferred belief), with $w(c, c')$ the link weights above (set link, run links at distances 1–3):
$$\text{link}_j(c) = \sum_{c'} h_j(c')\, w(c, c')$$
It is linear in the layer, so it is one matrix product per opponent and works unchanged on expected copies.

* **Letting a card go:** $\kappa_j(c) \propto e^{-\lambda\, \text{link}_j(c)} \cdot \text{penalty}(c)^{\gamma}$. Unlinked cards (the outliers) go first, and among cards of similar links the costlier ones: people drop high cards before low ones. $\gamma = 0$ means points don't matter. The card a player draws is scored against their hand the same way.
* **Taking a card** (the discard, or a May-I): more likely the more it links to the player's hand, plus the points-swap chance $s(c)$ for low cards; scaled so the averages match the measured take and May-I rates ($\alpha$, $\beta$).

**Both directions use the same numbers.** Backwards, $P(\text{discard } c \mid \text{hand})$ and $P(\text{take } c \mid \text{hand})$ are the likelihoods of the updates above. Forwards, they are $\kappa_j$ and the chance a player ahead intercepts a card the agent wants. So one fit (stage 1 of the tuning, replaying recorded games and scoring how well the model predicts the HeuristicAgents' real discards and pickups) serves both, with no separate settings.

**Which agent uses it:**

| Agent | Belief layers | Behaviour |
| :--- | :--- | :--- |
| `ProbabilisticAgent` | Counting (even spread) | None: every card equally likely to be let go ($\kappa = 1$), measured average take and May-I rates |
| `BayesianAgent` | Inferred, updated by the behaviour model | The behaviour model on the inferred layers |
| `OpenHandAgent` | The truth | The same behaviour model on the true layers |

The availability model asks the belief, not the agent: the hidden copies of each card in each place, how likely each opponent is to let each card go, and how likely each player is to take it. Each belief answers in its own way.

### Rebalancing
After every update, all layers are adjusted so that both conservation rules hold again.

**Proposed:** iterative proportional fitting (alternately rescale each card's row to sum to 2, then each layer to its size, until both hold). It is standard, fast for this size, and converges whenever a solution exists. Known cells stay fixed.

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

The `BayesianAgent` and the `OpenHandAgent` share one behaviour model (Section 2, *One behaviour model, two directions*), so they differ only in where they believe the cards are. The `OpenHandAgent` is therefore a ceiling for this decision method with this model of how people behave, not an absolute ceiling (which would need each opponent's real policy).

The gaps between them answer the question:
* **OpenHand − counting:** the most that awareness can be worth with this decision method. If it is small, focusing on your own hand is close to optimal and inference can't add much.
* **Bayesian − counting:** how much of that the inference captures.
* **OpenHand − Bayesian:** what better inference could still gain, and so how much effort the likelihood matrices deserve.

The `BayesianAgent` is expected to beat the `ProbabilisticAgent`, and with this design any difference is due to the belief alone.

### Calibration of the horizon model (stage 2, first step)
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

  Discards supplied over half of them, and the horizon model counted only the stock. The horizon had been standing in for the discard routes.

### The availability model (built: stage 2)
The formulas are in `probabilistic_agent_theory.md`, Section 2. In outline:
* **How long the round lasts:** a table measured from games, $P(k)$, replaces the horizon. There is no optimism setting.
* **Chances per turn,** by four routes: the upstream discard, a stock draw, other opponents' discards via May-I (if the active player declines them and no one ahead calls), and each May-I's own stock card. Each opponent's discard is their stock draw thrown back (at the measured rate) or a card from their hand weighted by $\kappa_j(c)$, how likely they are to let card $c$ go. **This is where the beliefs differ:** counting-only $\kappa = 1$ (a random unseen card); truth and inferred, from the shared behaviour model on their layers (Section 2).
* **Every meld counts.** The chance of completing the objective counts every run and set the cards held or arriving could make, not one planned meld per requirement:
$$p_{win} = \sum_k P(k)\; P_k(\text{enough sets})\; P_k(\text{enough runs})$$

**One change from the proposal.** As first proposed, each requirement was met by one planned meld, with its chance from its own missing cards. The calibration check showed that was still far too pessimistic (predicted 21%, actual 53%): players switch to whichever melds come together. Counting every meld fixed it.

**Results** (`probabilistic_agent_theory.md`, Section 6):
* **Calibration:** predicted 52%, actual 53%; Brier 0.190 (horizon model: 0.274); AUC 0.78 (0.74).
* **Play:** 43.6 ± 11.0 points per game better than the horizon model at its best setting, and a game win of 37.5% (control 25.5%), with no settings tuned.
* **Speed:** about 4 times slower (6.2 s per game against 1.6 s, one process).

**Parameters,** measured from games (`measure_availability.py`, saved in `availability_params.json`): the turns-left table, by players, round and circuit; how often an active player takes the top discard ($\alpha$: 18–37% by round); and how often an eligible player calls May-I ($\beta$: 6–37%, highest in the sets rounds). They were first measured with the horizon-based agent in seat 0, then re-measured with the availability-model agent (rounds 5–12% shorter, take rates 1–3 points higher); a second pass with the agent using the new values changed nothing beyond noise. Re-measure whenever seat 0's agent changes materially.

**Known simplifications:**
* the chances per turn are treated as fixed for the rest of the round;
* the stock is never rebuilt;
* cards arrive independently, and sets and runs are independent (apart from the turn budget);
* the plan that decides which cards are deadwood is greedy (an exhaustive joint-chance plan didn't play better; see the ProbabilisticAgent doc, Section 6).

### Rules for the experiments
* **The truth view is for experiments only.** It needs a privileged view of the game that no agent in a real game (such as the Godot game) may use.
* **The stock's order stays unknown.** An agent that also knew it would set an absolute ceiling, but no inference could reach it, so it says little about what the `BayesianAgent` could achieve.
* **Tune each version's settings before comparing.** Settings such as the threat and survival weights absorb a model's errors, and better information may change which values play best.
* **Calibration is a check on each belief.** With the availability model, a better belief should give better-calibrated and better-ranked predictions (Brier and AUC), as well as better play.
* **Opponents shape the answer.** All of this is measured against `HeuristicAgent`s, which play like people (Section 6), so information may be worth more or less against other opponents.

---

## 5. Staged plan (agreed)

1. **Counting-only `BeliefState`** (done: `belief_state.py`): the belief tensor and conservation rules, built from what has been seen, with no likelihood step. Unseen cards are spread over the opponents' unknown cards and the stock, in proportion to how many unseen cards each holds. This satisfies both conservation rules exactly, so no rebalancing is needed yet. Both rules are checked at every decision of simulated games (`tests/test_belief_state.py`). The `ProbabilisticAgent` now reads its unseen cards and opponents' known cards from it, and plays exactly as before.

   **It doesn't change any probability, by design.** With unseen cards spread evenly, the stock is a random selection of the unseen cards, so drawing from the stock has exactly the same odds as drawing from all unseen cards. The only exceptions are stock rebuilds: a player who remembers the buried discards knows what a rebuilt stock contains. That needs the event stream in stage 4.

   It is recomputed from the `PlayerView` at each decision. That works only while nothing is inferred: the view holds running totals (what each opponent picked up, discarded and laid), not the order of events or the table at the time.
2. **Availability model** (done: `availability.py`, Section 4): $p_{win}$ from where each needed card is, inside the EV formula. With the counting-only belief it is now the `ProbabilisticAgent`'s only $p_{win}$; the horizon is gone.
3. **Truth view and `OpenHandAgent`:** a privileged, experiment-only view that fills the belief tensor with the real hands and the stock's contents. Measuring it against stage 2 gives the most that awareness can be worth. In three steps:
   1. **Refactor:** the availability model asks the belief for the hidden copies of each card in each place, the chance each opponent lets each card go, and the chance each player takes it. The counting belief gives today's answers, checked by trace replay to leave the `ProbabilisticAgent`'s decisions unchanged.
   2. **Behaviour model** (Section 2): the link matrix, $\kappa$ and take chances, fitted by replaying recorded games. Shared code that stage 4 reuses.
   3. **`OpenHandAgent`:** the truth layers, in a separate experiment-only module (`open_hand.py`) and the only code that reads the hidden game state. Measured against the `ProbabilisticAgent` first with locations only (uniform behaviour), then with the behaviour model, to see which part of awareness matters; `undown_threat` re-checked for each.

   **Decision point:** if the gap is small, stop here rather than build the inference.

   **Outcome:** stopped here (Section 8). With the EV method the gap is too small to measure; with rollouts it is real per decision, but a belief from public information recovers little of it and the one rollout agent tried played worse.
4. **Likelihood updates (`BayesianAgent`):** not built; a sampled belief was tried offline instead (Section 8). As planned: the likelihood matrices from Section 2, first measured from games, then tuned, and rebalancing. Measured against stages 2 and 3.

   **Updating is a Markov process:** the belief summarises everything seen so far, so each event updates it and is then forgotten; no history is stored. But each update has to be applied **as the event happens**, with the table as it was then: an opponent discarding the 9♠ while a 5–8♠ run is on the table means something different from the same discard before that run existed. So this stage needs:
   * **a public event stream:** the game tells every agent about each public event as it happens (a pickup, discard, May-I or placement), with the public state at that moment;
   * **a belief kept between turns:** the agent updates its belief from each event instead of rebuilding it from a `PlayerView` at its own decisions.
5. **New decisions:** threat from each opponent's layer, and defensive table play (Section 3, *Placing Key Cards*).

---

## 6. Lessons from the ProbabilisticAgent (proposed constraints)

* **More accurate is not automatically better.** Two "more correct" maths fixes made the `ProbabilisticAgent` more cautious and cost 9–12 points per game (`probabilistic_agent_theory.md`, Section 6). Each Bayesian step should be tested by itself on matched deals, as an on/off setting, before it is kept.
* **Opponent threat needs care.** A down opponent's remaining cards are, by construction, not currently placeable; they become so only as runs on the table grow. The `ProbabilisticAgent`'s threat now models this (`probabilistic_agent_theory.md`, Section 2.5), reading each opponent's expected cards from the belief, so a sharper belief sharpens the threat too.
* **Optimism pays against these opponents.** The best `ProbabilisticAgent` assumes rounds last about 25 circuits, more than double the real average. The BayesianAgent's hand potential may need a similar optimism setting.
* **People rarely play defensively** (the owner's experience). They seldom decide winning is hopeless and start shedding high-value cards; the main exception is wariness of collecting Aces for a set objective that hasn't come together after several turns. This agrees with the experiments: every change that made the `ProbabilisticAgent` more defensive cost points. Two consequences:
  * **Inference:** opponents who keep building keep pointing at the same target all round, so their pickups and discards should reveal it, and the likelihoods can assume they are still chasing it.
  * **Defence:** the EV agents need not play like people, only score well, so they should defend only where measurement shows it pays. The `OpenHandAgent` will show whether defending pays even with perfect knowledge.
* **The opponents shape the results.** Every result so far is against `HeuristicAgent`s (`heuristic_agent_theory.md`). Likelihood matrices learned from their games describe *their* habits, so the agent should also be tested against `ProbabilisticAgent`s and, eventually, people.

---

## 7. Open questions

1. **Likelihood matrices:** one per kind of objective, built from parameters (Section 2, *Likelihood matrices*). Still open: should they also depend on the round's progress (early pickups are speculative, late ones targeted)?

   **Proposed (Option B), to be decided by the data:** rather than a separate matrix for each stage of the round (a progress dimension), each parameter gets an early and a late value and slides between them:
   $$\theta(t) = \theta_{early} + (\theta_{late} - \theta_{early}) \cdot \min(1,\ t / T)$$
   $t$ is the circuits played so far; $T$ is when the round counts as late (for example, its measured average length). This doubles the parameters (about 5 → 10 per matrix) rather than tripling them, as three progress bands would, and changes smoothly. Expected shape: early, weaker links and a higher chance of a points swap ($s(c)$); late, stronger links. A per-opponent measure of progress (how many cards they have picked up this round) could replace circuits later.

   **Decided by tuning stage 1:** the counts of what players held when they picked up or discarded each card can be split into early and late at no extra cost. If the link strengths barely differ, the progress term is dropped.
2. **Opponents who are down:** their pickups are Key Cards for the table, not meld-building. Should their updates use a separate, simpler rule?
3. **Discard pile layer:** it is known exactly. Keep it as a layer for uniformity, or treat it as part of the "known" mask?
4. **Hand potential vs EV:** resolved (Section 4). The hand potential (the availability model) works out $p_{win}$ inside the `ProbabilisticAgent`'s EV formula, so the two agents differ only in their belief and can be compared directly.

---

## 8. Results: what awareness is worth

**In short.** Knowing opponents' hands helps only through Monte Carlo rollouts, and even perfect knowledge adds about 2–3 points to a single discard decision. A belief inferred from public information recovers under 1 point of that. The EV method gains nothing from knowing the hands, and the one attempt to play with rollouts did worse than the `ProbabilisticAgent`. With the methods tried, focusing on your own hand, plus counting, is the better strategy.

The scripts are in `experiments/awareness/`. Points are penalties: in play tests a positive difference is worse; per-decision figures are given as points gained.

### With the EV method (play tests)
800 matched games (seeds 17000–17799), seat 0 against three `HeuristicAgent`s, difference from the `ProbabilisticAgent` (counting):

| Belief | Points per game |
| :--- | :--- |
| Truth for card locations only, before the thrown-back route | +11.0 ± 10.3 |
| Truth for card locations only, after it | +0.9 ± 10.4 |
| Truth in every part of the belief, after it | +6.3 ± 10.1 |
| Truth for locations, both agents with the agent's own May-I rule | 0.0 ± 10.4 |
| Truth in every part, both with the May-I rule | +3.3 ± 10.7 |

* **No measurable gain.** Anything under about 10 points per game can't be detected at 800 games, and nothing points to a gain.
* **The May-I rule was set aside.** Counting a May-I only for cards the agent's own rule would call agrees with its calls 95.5% of the time, but made both agents about 12 points worse and far slower (36 s per game): it exposes the shortfall below.
* **$p_{win}$ is still too low late in the round.** Predicted 0.675, completed 0.778 (10,882 predictions). By the Kaplan-Meier chance of holding the objective within $k$ turns, the model is too high early (0.172 against 0.107 at $k = 1$) and 8–9 points too low from $k = 10$. No missing route was found: 96% of the cards in late melds were already held or wanted. Open.

### Rollouts on sampled positions (offline)
Positions are seat 0's discard decisions, while not down, in games of four `HeuristicAgent`s. Every candidate discard is played to the end of the round many times, each seat following a fast policy, and the candidates are compared by seat 0's points minus the opponents' average. **Truth** rollouts keep the real hands and reshuffle only the stock; **counting** rollouts reshuffle every card seat 0 can't see (`PlayerView.lookahead`). Choices are judged on truth rollouts they didn't use. Seat 0 plays on as a `HeuristicAgent` in every rollout, so each figure is the value of improving one decision, and the values don't add up over a game.

**Truth against counting** (202 positions from 100 games, 200 rollouts per candidate, opponents simulated by their own code):

| Comparison | Points gained per decision |
| :--- | :--- |
| Truth's choice over counting's | 3.1 ± 1.2 |
| Truth's choice over the `HeuristicAgent`'s discard | 5.6 ± 1.7 |
| Counting's choice over the `HeuristicAgent`'s discard | 2.5 ± 1.5 |

* **The gain is in seat 0's own score** (2.5 ± 1.1 fewer points; it goes down 2.1 percentage points more often), not in starving opponents: the discard is taken or May-I'd equally often.
* **Defensive discards have no support.** A card the next player holds a run neighbour for is taken about 20 percentage points more often, yet discarding it costs seat 0 nothing measurable (−0.3 ± 1.0 points).
* **Simple features don't explain it.** A link in the stock is worth no more than one in an opponent's hand (1.6 ± 0.7 against 1.3 ± 0.7 points), and fitted terms for where the linking cards are recovered nothing.
* **It doesn't depend on knowing the opponents' code.** With opponents simulated by the behaviour model in both arms, truth over counting is 2.6 ± 1.1.

**A sampled Bayesian belief** (`bayes_belief.py`). Deals of the unseen cards are drawn by Metropolis sampling: cards an opponent publicly took stay in their hand, and swaps of the other cards are accepted according to how well the deal explains each opponent's discards, takes, passes and May-I decisions this round, scored by the behaviour model. An opponent's hand at the time of a past action is rebuilt from the dealt hand (public departures since added back, public arrivals removed, the rest scaled to the hand size they had). Against the real hands (91 positions):

| Belief | Mean squared error | AUC |
| :--- | :--- | :--- |
| Counting | 0.163 | 0.63 |
| Takes, passes and May-Is only | 0.159 | 0.67 |
| Discards only | 0.154 | 0.71 |
| All actions | 0.151 | 0.72 |

* **It finds linked cards and is blind to isolated ones.** On cards an opponent holds that are linked to others in their hand it puts 0.32 expected copies (counting 0.23); on isolated ones 0.21 (counting 0.22), the same as on cards they don't hold.
* **Importance weighting failed** (a few of 3,000 random deals took all the weight); sampling by swaps fixed it. About 12 s per position for 200 deals.

**Rollouts from the belief** (behaviour-model opponents; points gained over counting's choice):

| | 202 positions, all circuits | 304 positions, circuit 6 on |
| :--- | :--- | :--- |
| Truth | 2.6 ± 1.1 | 1.9 ± 0.9 |
| Belief | 0.8 ± 1.0 | 0.85 ± 0.95 |
| Publicly taken cards pinned, no inference | 0.7 ± 1.2 | 0.2 ± 0.9 |

The belief recovers under half of truth's gain, and matches truth only from circuit 11 (3.1 ± 2.7 against 3.4 ± 2.6).

**Rollouts against the EV method** (270 late-round positions; points gained over the `ProbabilisticAgent`'s discard, by rollouts per candidate):

| Rollouts per candidate | Counting | Belief | Truth |
| :--- | :--- | :--- | :--- |
| 200 | 2.7 ± 1.4 | 3.3 ± 1.3 | 4.2 ± 1.4 |
| 100 | 1.5 ± 1.3 | 2.5 ± 1.2 | 3.9 ± 1.4 |
| 50 | 0.9 ± 1.3 | 1.9 ± 1.2 | 3.3 ± 1.3 |

* **The `OpenHandAgent` (EV method, truth) gains nothing here either:** −0.7 ± 1.0.
* **The EV method ranks candidates reasonably but exaggerates the differences.** Within a decision its EV explains 37% of the real differences between candidates (card features alone: 16%), with a slope of 0.67; its chances of going down and out have slopes of 0.61 and 0.60. Fitted corrections gained nothing (0.4 ± 0.7).
* **A shortlist keeps most of the gain.** Counting rollouts on the EV method's top four, 200 each: 2.3 ± 1.1. Narrowing in stages (top eight for 25 rollouts, four for 25 more, two for 150 more; 600 rollouts) gives 2.4 ± 1.4.

### The rollout agent (play test)
The `ProbabilisticAgent`, except that discards from circuit 6 on, while not down, are chosen by counting rollouts with the staged plan above (about 17 such decisions per game; the rollouts overrule the EV choice in about three quarters of them). Stopped at 250 of 800 matched games:

* **19.8 ± 16.5 points per game worse** than the `ProbabilisticAgent`; game win 42% against 47%; about 300 s per game against 18 s.
* **Worse the more often the rollouts overruled the EV method:** −4.9 ± 26.7 in games with 9 or fewer overrules, +43.8 ± 28.4 with 15 or more.
* **The cause is untested.** Either the rollouts' continuation (a `HeuristicAgent`) clashes with the agent's real play (the EV method), or the per-decision gains don't add up over a game.

### Using opponents' coming melds (stages A–E, play tests)
A different use of awareness: not where the cards are, but which melds the opponents who aren't down will lay, since a card that fits one can be laid off once they are down. Stages A–E use the `OpenHandAgent` (true hands) as a ceiling; the ideas that paid were then tried with public information only. Matched deals, seat 0 against three `HeuristicAgent`s unless stated; points per game against the plain agent (negative is better), 95% intervals. Code: `experiments/awareness/collector.py`.

| Stage | The idea | Best result |
| :--- | :--- | :--- |
| A | Once holding the objective, take discards and keep cards that fit opponents' coming melds | −1.6 ± 10.6 (600 games); collecting for pairs and 3-card runs too: +11.8 ± 11.3 |
| B | Before the objective, prefer to throw cards that won't fit theirs (an EV tie-break) | −0.4 ± 9.4 (600) |
| C | Throw the card an opponent is one short of, when we hold another that then goes on their meld | +0.7 ± 7.5 (600) |
| D | Plan the hand counting cards that fit their coming melds as partly free (weight $w$): less deadwood, fewer turns to shed | −10.4 ± 7.3 at $w$ = 0.25; −9.7 ± 7.2 at 0.1 (1,500 each) |
| E | Steer away from melds the upstream player is collecting (they won't discard those cards) | +7.2 ± 7.5 at $w$ = 0.25; +13.3 ± 7.5 at 0.5 (1,500) |

* **Only stage D paid, and only at a light weight.** $w$ = 1 cost 52 points a game and 0.75 cost 18: counting such cards as fully free keeps far too much. Planning the objective around them (the second plan) adds 3.1 ± 3.9 of the 10; going down was no later.
* **Stage E's ceiling is negative.** It changed about 45 decisions a game, so it is a real effect: giving up the seeds that best fit one's own hand costs more than being starved by the upstream player. A version from public information was not built.

**Stage D from public information** (`_public_melds` in `agents.py`): an opponent's coming melds are guessed from the cards they are known to hold, those picked up from the discard pile and not since thrown or laid.

| Agent | Opponents | Games | Points per game |
| :--- | :--- | :--- | :--- |
| `HeuristicAgent`, as a discard tie-break | Easy | 16,000 (+ 4,000) | −2.2 ± 2.5 (−3.7 ± 5.0) |
| `ProbabilisticAgent`, $w$ = 0.25 | Easy | 4,500 | −2.6 ± 4.3 |
| `ProbabilisticAgent`, $w$ = 0.25 | Hard | 1,500 | −2.7 ± 5.9 |

* **Public information keeps a quarter of the gain at most.** Pickups reveal little: the Hard version changes about 2 decisions a game, the Easy tie-break about 16. The Easy tie-break (keep, of its equal discards, the one that fits) costs nothing and is kept (`layoff_tiebreak`); the Hard version slows each game by about 5% for a gain that wasn't confirmed, and is not.
* **Not tried:** discards and refused discards as evidence against a meld.

### Where this leaves the design
* **The `BayesianAgent` is not built.** Its best case is under 1 point per decision, through a method that didn't survive a play test.
* **Parked:** play that looks at the game standing (helping a downstream opponent go out to bust the leader); a belief over which melds each opponent is chasing; the late-round $p_{win}$ shortfall; the meld-plan tie-break (two plans level on $p_{win}$ are separated by rounding, and the EV can swing by about 15 points); a rollout agent whose continuation matches its own play.
* **Every result is against `HeuristicAgent`s.**
