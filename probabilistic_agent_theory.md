# ProbabilisticAgent: Mathematical Architecture

The `ProbabilisticAgent` (in `agents.py`) chooses pickups, May-Is, going down and discards by **expected value (EV) in penalty points**. For each option it evaluates the hand that option would leave and picks the best. Table play (placing Key Cards) uses the `HeuristicAgent`'s rules.

All of its information comes from a `PlayerView`: its own hand plus public information (`player_view.py`).

---

## 1. Ingredients

| Symbol | Meaning |
| :--- | :--- |
| $N$ | Number of opponents. |
| $U$ | Unseen cards: two of every card, minus the table, buried discards, the agent's hand and cards opponents are known to hold. |
| $H$ | Draws expected to remain this round (Section 2.1). |
| $p_{win}$ | Chance of completing the round objective (1 once down). |
| $p_{lose}$ | Chance that an opponent goes out on their next turn. |
| $p_{out}$ | Chance of going out. |
| $D$ | Deadwood: cards outside the planned melds that cannot be placed on the table ($D_{pts}$ in points). |
| $T$ | The penalty value of the whole hand. |
| $Opp$ | The opponents' expected penalties. |
| $w$ | `risk_weight` (default 1). |

### Cards opponents are known to hold
For each opponent: cards picked up (including May-Is), minus cards they have since discarded, minus cards they have laid on the table (`player_laid_counts`). Cards they hold that were never seen are unknown.

---

## 2. Probability Engines

### 2.1 Remaining draws (`_remaining_draws`)
$$H = \max(\text{min\_horizon},\ \text{expected round length} - \text{circuits played}) + \text{offset}$$
The expected round length is `expected_horizon_3p` or `expected_horizon_4p` circuits. `min_horizon` stops the estimate collapsing when a round runs longer than average.

### 2.2 Drawing copies of one card (`_chance_of_copies`)
For a set needing $d$ more cards of a rank with $a$ copies unseen, the exact hypergeometric chance that $H$ draws from $U$ include at least $d$ of them:
$$P = 1 - \sum_{k=0}^{d-1} \frac{\binom{a}{k}\binom{U-a}{H-k}}{\binom{U}{H}}$$

### 2.3 Drawing one of each card (`_chance_of_each`)
For a run missing cards $1..m$ with $a_1..a_m$ copies unseen, the chance that the same $H$ draws include at least one of each (inclusion–exclusion over the cards that could be missed):
$$P = \sum_{S \subseteq \{1..m\}} (-1)^{|S|} \frac{\binom{U - \sum_{i \in S} a_i}{H}}{\binom{U}{H}}$$

### 2.4 Completing the objective (`_find_best_seed_allocation`)
Every partial meld in the hand (a "seed") is scored with 2.2 or 2.3. The best seed is chosen greedily, its cards are set aside, and this repeats until the objective's melds are covered:
$$p_{win} = \prod_{\text{chosen seeds}} P_{seed} \times 0.01^{\text{melds with no seed}}$$
(Greedy, so not guaranteed to find the best combination.)

### 2.5 Opponent threat (`_calculate_avalanche_threat`)
Let $k$ be the share of unseen cards that are Key Cards (could be placed on the table).
* An opponent who is down with $h$ cards goes out next turn if, after drawing, at least $h$ of their $h+1$ cards can be placed (the last one is discarded):
$$t = (h+1)\,k^h(1-k) + k^{h+1} \qquad (t = 1 \text{ if } h = 0)$$
* An opponent who isn't down: $t = $ `undown_threat` (default 0.02).

$$p_{lose} = 1 - \prod_{\text{opponents}} (1 - t), \quad \text{clipped to } [0.01, 0.99]$$

### 2.6 Going out
After completing the objective, every deadwood card needs one more turn to be discarded, and the agent must survive each of those turns:
$$p_{out} = p_{win} \times (1 - p_{lose})^{D}$$

---

## 3. The Expected Value (`_outlook`)

Each opponent is treated as a separate pairwise comparison, so the agent's own penalty counts once per opponent:

$$\text{Penalty}_{now} = \begin{cases} D_{pts} & \text{if down} \\ T & \text{otherwise} \end{cases}$$
$$\text{Penalty}_{later} = (p_{win} - p_{out})\,D_{pts} + (1 - p_{win})\,T$$
$$\text{Risk} = w \cdot N \cdot \big(p_{lose}\,\text{Penalty}_{now} + (1 - p_{lose})\,\text{Penalty}_{later}\big)$$
$$\text{Reward} = (1 - p_{lose})\; p_{out}\; Opp$$
$$EV = \text{Reward} - \text{Risk}$$

$Opp$ adds, for each opponent, the value of cards they are known to hold plus their other cards at the average value of an unseen card.

---

## 4. Decisions (`select_action`)

* **Discard:** the card whose removal leaves the highest EV.
* **Pickup:** simulate taking the discard and then making the best discard; take it if that EV beats the current hand by at least 1 point.
* **May-I:** the hand with the discard is evaluated with one extra draw (offset +1). The blind penalty card costs its average value unless the agent goes out:
$$\text{Cost} = w \cdot N \cdot \text{avg unseen card value} \cdot (1 - p_{out})$$
Call if $EV_{with\ card} - \text{Cost} > EV_{now}$.
* **Go down:** compare the EV of waiting with the EV after going down and placing every Key Card (evaluated on a look-ahead copy of the game, which also counts the new Key Cards this gives opponents). Melds are chosen as by the `HeuristicAgent` (least deadwood).

### Objective-first mode
With `objective_first=True`, until the agent holds the objective it ignores points and opponents:
* **Discard:** keep the best $p_{win}$ (ties: discard the highest-value card).
* **Pickup / May-I:** take the card if it multiplies $p_{win}$ by more than `pickup_ratio` / `may_i_ratio`.

Once it holds the objective (or is down) it uses the EV logic above.

---

## 5. Settings

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `expected_horizon_3p`, `expected_horizon_4p` | 14.5, 10.9 | Expected round length in circuits. |
| `min_horizon` | 3 | Fewest draws ever assumed to remain. |
| `risk_weight` | 1.0 | Caution: weight on the agent's own penalty. |
| `undown_threat` | 0.02 | Per-turn threat from an opponent who isn't down. |
| `objective_first`, `pickup_ratio`, `may_i_ratio` | off, 1.1, 1.5 | Objective-first mode. |

`tune_probabilistic.py` sweeps these settings on matched deals against `HeuristicAgent`s.

---

# BayesianAgent (planned)

The `BayesianAgent` will extend the `ProbabilisticAgent` by replacing "unseen cards are spread evenly" with beliefs about where each card is. The design is in its class docstring (`agents.py`); in outline:

* **Belief tensor:** suits × ranks × (players + stock + discard pile + table). Each cell is the expected number of copies of a card in that place. Each card's copies sum to 2, and each place's cards sum to its known card count.
* **Updates:** an opponent's pickup raises the chance of related cards in their hand, through per-objective likelihood matrices (52 × 52); their discards lower it. Every update is followed by rebalancing so both sums still hold. The matrices are to be tuned by optimisation.
* **Use:** the same EV engine, reading draw chances from the stock layer and threats from each opponent's layer. It adds defensive discards and Key Card placements that avoid unlocking opponents, or deliberately unlock one to make another bust.
* **First step:** a counting-only `BeliefState` with no likelihood step: unseen cards spread evenly, using only what has been observed. It fixes the remaining bookkeeping (top discard, stock rebuilds) and gives a baseline that shows exactly what the Bayesian updates add.
