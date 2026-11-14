# ProbabilisticAgent: Mathematical Architecture

The `ProbabilisticAgent` (in `agents.py`) chooses pickups, May-Is, going down and discards by **expected value (EV) in penalty points**. For each option it evaluates the hand that option would leave and picks the best. Table play (placing Key Cards) uses the `HeuristicAgent`'s rules (see `heuristic_agent_theory.md`).

All of its information comes from a `PlayerView`: its own hand plus public information (`player_view.py`).

This document describes the **current** formulas and, where they changed, the **previous** ones (commit `955caff` and earlier, "old maths"). Section 6 summarises what the experiments say about each change.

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
| $\theta$ | `threat_scale` (default 1). |
| $\sigma$ | `survival_weight` (default 1). |

### Cards opponents are known to hold (`_known_held`)
For each opponent: cards picked up (including May-Is), minus cards they have since discarded, minus cards they have laid on the table (`player_laid_counts`). Cards they hold that were never seen are unknown.

* **Previous (L1):** laid cards were not subtracted, so a card picked up and then laid on the table was counted twice (on the table *and* still in the opponent's hand). This made those cards look scarcer than they are.

---

## 2. Probability Engines

### 2.1 Remaining draws (`_remaining_draws`)
$$H = \max(\text{min\_horizon},\ \text{expected round length} - \text{circuits played}) + \text{offset}$$
The expected round length is `expected_horizon_3p` or `expected_horizon_4p` circuits. The offset is +1 when evaluating a May-I (the extra card arrives without using a turn).

* **Previous (L2):** $H = \max(1,\ \text{expected} - \text{circuits} + \text{offset})$. Once a round outlasted the estimate, the agent assumed one draw remained, so every unfinished meld looked nearly hopeless.

**Constraint:** this is the agent's most important setting and the least principled one. "Round length" is really a dial for how optimistic the agent is about completing melds. The measured average round length (10.9 circuits with 4 players) plays worse than 25, because a longer horizon makes the agent keep building rather than panic.

### 2.2 Drawing copies of one card (`_chance_of_copies`)
For a set needing $d$ more cards of a rank with $a$ copies unseen, the exact hypergeometric chance that $H$ draws from $U$ include at least $d$ of them:
$$P = 1 - \sum_{k=0}^{d-1} \frac{\binom{a}{k}\binom{U-a}{H-k}}{\binom{U}{H}}$$

* **Previous (L3):** the binomial approximation, drawing with replacement:
$$P = 1 - \sum_{k=0}^{d-1} \binom{H}{k} p^k (1-p)^{H-k}, \qquad p = a/U$$

### 2.3 Drawing one of each card (`_chance_of_each`)
For a run missing cards $1..m$ with $a_1..a_m$ copies unseen, the chance that the same $H$ draws include at least one of each (inclusion–exclusion over the cards that could be missed):
$$P = \sum_{S \subseteq \{1..m\}} (-1)^{|S|} \frac{\binom{U - \sum_{i \in S} a_i}{H}}{\binom{U}{H}}$$

* **Previous (L3):** each missing card was treated independently, $P = \prod_i P_i$, using 2.2 with $d=1$. This ignores that the same $H$ draws must cover every gap.

**Note (both 2.2 and 2.3):** the draws are treated as coming from all unseen cards, although many are in opponents' hands. That gives the right odds: if nothing is known about where unseen cards are, the stock is a random selection of them, so drawing from it has the same odds as drawing from all of them, one card per turn or all at once. The unseen cards come from the counting-only `BeliefState` (`belief_state.py`). The odds would become more accurate only by inferring where cards are from opponents' choices (the Bayesian step, `bayesian_agent_theory.md`). They ignore discards the agent could take, and opponents taking cards it needs.

### 2.4 Completing the objective (`_find_best_seed_allocation`)
Every partial meld in the hand (a "seed") is scored with 2.2 or 2.3:
* **Set seed:** each rank held, needing $\max(0, 3 - \text{held})$ more.
* **Run seed:** each 4-card window of a suit with at least one card held, needing the missing positions.

The best seed is chosen greedily, its cards are set aside, and this repeats until the objective's melds are covered:
$$p_{win} = \prod_{\text{chosen seeds}} P_{seed} \times 0.01^{\text{melds with no seed}}$$
(Greedy, so not guaranteed to find the best combination. Unchanged from the previous version.)

The copies still drawable are counted from the whole hand, so a card set aside for one meld is still held and doesn't count as drawable for the next. Previously they were counted from what was left of the hand, so with 7♠ 7♥ 7♦ and 5♠ 6♠ 8♠, the run 5–8♠ saw two 7♠ to draw instead of one. The fix played 5.2 ± 9.0 points per game worse (800 matched deals, not significant), most likely because it removed a little hidden optimism; the horizon is to be re-tuned (Section 2.1).

### 2.5 Opponent threat (`_calculate_avalanche_threat`)
Let $k$ be the share of unseen cards that are Key Cards (could be placed on the table now).

**Current.** An opponent who is down with $h$ cards goes out next turn if, after drawing, at least $h$ of their $h+1$ cards can be placed (the last one is discarded). Treating each card as placeable with chance $k$:
$$t = \min\!\Big(1,\ \theta\,\big[(h+1)\,k^h(1-k) + k^{h+1}\big]\Big) \qquad (t = 1 \text{ if } h = 0)$$

**Previous (L5):**
$$t = k \cdot \left(\frac{h}{U}\right)^{h-1}$$
"The drawn card is a Key Card, and the cards already held are all Key Cards with chance $h/U$ each". The second factor has no clear meaning; in practice it makes a down opponent with 2 or more cards almost harmless.

An opponent who isn't down: $t = $ `undown_threat` (0.02) in both versions.
$$p_{lose} = 1 - \prod_{\text{opponents}} (1 - t), \quad \text{clipped to } [0.01, 0.99]$$

**How different are they?** With $k = 0.3$ and roughly 80 unseen cards:

| Opponent's cards $h$ | Previous $t$ | Current $t$ ($\theta = 1$) |
| :--- | :--- | :--- |
| 1 | 0.30 | 0.51 |
| 2 | 0.0075 | 0.22 |
| 3 | 0.0004 | 0.08 |
| 4 | ≈ 0 | 0.03 |

**Constraint (why the current formula over-rates the threat):** it treats the cards an opponent still holds as random unseen cards, each placeable with chance $k$. But a down opponent has already placed every card they could, so the cards they hold are, by construction, *not* Key Cards right now. They become placeable only when the table changes (a new meld or an extended run). The true threat lies between the two formulas: the drawn card is placeable with chance $k$, but each held card is placeable with a much smaller chance. $\theta$ is a crude stand-in for this. A cleaner model would give held cards their own, lower chance (e.g. the share of unseen cards that *became* Key Cards since the opponent's last turn).

### 2.6 Going out
After completing the objective, every deadwood card needs one more turn to be discarded, and the agent must survive each of those turns:
$$p_{out} = p_{win} \times (1 - p_{lose})^{\sigma D}$$

* **Previous (L4):** $p_{out}$ did not exist. Completing the objective earned the full reward, but the deadwood was still counted as at risk (Section 3).

**$\sigma = 0$ is not the previous version.** It sets $p_{out} = p_{win}$, which also removes the deadwood from $\text{Penalty}_{later}$ in Section 3. The agent then stops caring about deadwood once the objective looks complete, which plays badly (Section 6).

**Constraint:** $(1 - p_{lose})^{D}$ assumes deadwood can only leave by one discard per turn and that $p_{lose}$ stays fixed. In practice deadwood often becomes placeable as the table grows, and $p_{lose}$ changes every turn. It also uses the threat from 2.5, so any over-estimate there is compounded here.

---

## 3. The Expected Value (`_outlook`)

Each opponent is treated as a separate pairwise comparison, so the agent's own penalty counts once per opponent:

$$\text{Penalty}_{now} = \begin{cases} D_{pts} & \text{if down} \\ T & \text{otherwise} \end{cases}$$
$$\text{Penalty}_{later} = (p_{win} - p_{out})\,D_{pts} + (1 - p_{win})\,T$$
$$\text{Risk} = w \cdot N \cdot \big(p_{lose}\,\text{Penalty}_{now} + (1 - p_{lose})\,\text{Penalty}_{later}\big)$$
$$\text{Reward} = (1 - p_{lose})\; p_{out}\; Opp$$
$$EV = \text{Reward} - \text{Risk}$$

$Opp$ adds, for each opponent, the value of cards they are known to hold plus their other cards at the average value of an unseen card.

**Previous (L4):**
$$\text{Penalty}_{later} = p_{win}\,D_{pts} + (1 - p_{win})\,T, \qquad \text{Reward} = (1 - p_{lose})\; p_{win}\; Opp$$
In words: once the objective is complete the agent collected the full reward, and the deadwood counted as a penalty only if the round ended before it went out.

In the current version, when the objective is complete but the agent fails to go out, it keeps its deadwood ($p_{win} - p_{out}$) and collects no reward.

**Constraint:** this is a one-step heuristic, not a true expectation over the rest of the round. It mixes "if the round ends now" and "if it continues" with $p_{lose}$ for a single turn, then treats the rest of the round as one outcome. Making one ingredient more accurate (2.5 or 2.6) can make the overall balance *worse*, because the other parts were implicitly tuned around the old values. That is what the experiments show (Section 6).

---

## 4. Decisions (`select_action`)

* **Discard:** the card whose removal leaves the highest EV.
* **Pickup** (`_discard_beats_stock`): compare the two real options, each followed by the best discard:
  * **Take the discard:** the EV with the known top card.
  * **Draw from the stock:** the EV averaged over the unseen cards, weighted by their copies.

  Both options include **going down this turn** when the card completes the objective: the card is worth the better of waiting and going down in the best way (see *Go down*).

  Take the discard only if it is strictly better. Taking the discard is worked out exactly as the turn will then play it, on a look-ahead copy of the game after the pickup, with every discard tried. For a stock card, to keep this fast, only discarding it or one of the hand's 3 best discards is tried. Cards that can't matter (not a Key Card and, while not down, sharing no rank with a held card and not within 3 ranks of one in its suit) are grouped by penalty value, with one evaluation per group.

  It also stops as soon as the stock is sure to win. A drawn card can always be discarded again, so no stock card is worth less than the current hand. If the discard is no better than the current hand, it draws from the stock at once (about 60% of pickups). Otherwise cards not yet evaluated count at the current hand's value.
  * **Previous:** take the discard if its EV beat the *unchanged* hand by at least 1 point. That isn't an option the agent has, so almost any card cheaper than its worst card looked like an improvement. It took the discard on 33% of turns; it now takes it on 20%, and plays 10.9 ± 10.2 points per game better (800 matched deals).
* **May-I:** the hand with the discard is evaluated with one extra draw (offset +1). The blind penalty card costs its average value unless the agent goes out:
$$\text{Cost} = w \cdot N \cdot \text{avg unseen card value} \cdot (1 - p_{out})$$
Call if $EV_{with\ card} - \text{Cost} > EV_{now}$.
  * **Previous (L6):** $\text{Cost} = \text{avg unseen card value} \times p_{lose}$, i.e. only the chance the round ends next turn, and not counted per opponent. The average also counted every unseen Ace twice in the number of cards (but once in the points), slightly lowering it.
* **Go down** (`_best_go_down`): one calculation, shared by the pickup, the go-down-or-wait decision and the choice of melds, so the agent does what its pickup assumed. Every legal way of going down is tried on a look-ahead copy of the game: lay the melds, place every Key Card, then make the best discard (if no card is left, the agent is out). The best EV and its melds are kept. The agent goes down, with those melds, if that beats waiting and making the best discard. Both options are scored after the discard because every turn ends with one. The look-ahead also counts the new Key Cards going down gives opponents.
  * **Previous:** waiting was compared with going down using the *first* melds found, both scored before the discard, and the melds were then chosen separately by least deadwood. The pickup didn't consider going down at all.
  * **Effect** (800 matched deals, seeds 52000–52799): 11.5 ± 7.9 points per game better than without it, a game win of 26.5% (the HeuristicAgent control: 25.5%), and the agent took a card and discarded it the same turn twice in 800 games (previously 8). Same speed (3.6 s per game).

### Objective-first mode
With `objective_first=True`, until the agent holds the objective it ignores points and opponents:
* **Discard:** keep the best $p_{win}$ (ties: discard the highest-value card).
* **Pickup / May-I:** take the card if it multiplies $p_{win}$ by more than `pickup_ratio` / `may_i_ratio`.

Once it holds the objective (or is down) it uses the EV logic above.

---

## 5. Settings

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `expected_horizon_3p`, `expected_horizon_4p` | 14.5, 10.9 | Expected round length in circuits. Best found: about 25 (4 players). |
| `min_horizon` | 3 | Fewest draws ever assumed to remain. |
| `risk_weight` | 1.0 | Caution: weight on the agent's own penalty. |
| `undown_threat` | 0.02 | Per-turn threat from an opponent who isn't down. |
| `threat_scale` ($\theta$) | 1.0 | Multiplies the threat from a down opponent (0 = only an empty hand is a threat). |
| `survival_weight` ($\sigma$) | 1.0 | Share of the deadwood turns the agent must survive to go out (0 = completing the objective counts as going out). |
| `objective_first`, `pickup_ratio`, `may_i_ratio` | off, 1.1, 1.5 | Objective-first mode. |

`tune_probabilistic.py` sweeps these settings on matched deals against `HeuristicAgent`s.

---

## 6. Evidence so far (4 players, matched deals, point difference: lower is better)

**Head-to-head** (800 games each, seeds 5000–5799). Each row's score against the HeuristicAgent:

| Agent | vs HeuristicAgent | Game win |
| :--- | :--- | :--- |
| Previous maths, horizon 30 | −40.5 ± 11.6 | 35.2% |
| Current maths, horizon 25 | −18.0 ± 11.6 | 27.1% |
| HeuristicAgent (control) | 0 | 24.5% |

**Leave-one-out** (800 games each, seeds 7000–7799, horizon 25). Each row undoes one change. A negative effect means undoing it helps, so the change was hurting:

| Change undone | Effect of undoing |
| :--- | :--- |
| L1 laid cards subtracted | +5.5 ± 6.0 (the change helps a little) |
| L2 minimum draws | −1.2 ± 5.0 (neutral) |
| L3 exact probabilities | −0.4 ± 6.6 (neutral) |
| **L4 going-out reward ($\sigma$)** | **−9.4 ± 7.1 (the change hurts)** |
| **L5 threat formula ($\theta$)** | **−12.1 ± 6.2 (the change hurts)** |
| L6 May-I cost | −2.7 ± 7.1 (neutral) |
| All undone (previous maths) | −27.4 ± 8.2 |

**What this means:** the two changes that make the agent more cautious (L4, L5) cost points; the bookkeeping fixes (L1, L2, L3, L6) are neutral or helpful. Against these opponents, an agent that plays to win does better than one that defends. This agrees with the objective-first experiments: chasing the objective single-mindedly nearly matches the best EV setting (+4.5 ± 15.1 points worse, not significant).

**Threat and survival sweep** (800 games each, seeds 9000–9799, horizon 25). Each cell is the setting's score against the HeuristicAgent:

| | $\sigma = 0$ | $\sigma = 0.5$ | $\sigma = 1$ |
| :--- | :--- | :--- | :--- |
| $\theta = 0$ | −11.7 | −36.7 | **−41.3** |
| $\theta = 0.25$ | −4.4 | −12.7 | −11.8 |
| $\theta = 0.5$ | 0.0 | −15.3 | −16.2 |
| $\theta = 1$ (current) | +2.9 | −17.8 | −17.9 |

* **Best: $\theta = 0$, $\sigma = 1$.** That is 23.4 ± 5.8 points per game better than the current agent, and level with the previous maths. In other words, ignore the threat from down opponents (until one has an empty hand), but keep the honest going-out reward.
* **$\sigma = 0$ is bad at every threat level**, for the reason given in 2.6.
* **Any threat from down opponents hurts.** Even $\theta = 0.25$ loses most of the gain. The threat estimate is not just too high; reacting to it at all makes the agent worse. Most likely, the reaction is too defensive: the agent breaks up melds to dump points, or holds back from going down, when opponents are less dangerous than the estimate says.
* **Still to do:** confirm on new seeds, then re-tune the horizon with $\theta = 0$.

### Objective-first results (400 games, horizon sweep)
* Best: horizon 15, pickup 1.05, May-I 1.2. About level with EV mode at horizon 25.
* May-I ratio 1.0 (call whenever the chance improves at all) is disastrous: about 90 points per game worse.

---

# BayesianAgent

See `bayesian_agent_theory.md`.
