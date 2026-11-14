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
| $P(k)$ | Chance the agent gets exactly $k$ more turns this round (Section 2.1). |
| $p_{win}$ | Chance of completing the round objective (1 once down). |
| $p_{lose}$ | Chance that an opponent goes out on their next turn. |
| $p_{out}$ | Chance of going out. |
| $D$ | Deadwood: cards outside the planned melds that cannot be placed on the table, even one after another ($D_{pts}$ in points). With a 5–8♠ run on the table, a spare 9♠ and 10♠ are both placeable (the 9♠ opens the end for the 10♠); a second 9♠ is not. Previously only cards placeable at once were left out, and every copy of them. The change was neutral in play (+1.4 ± 5.6 points per game, 800 matched deals). |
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

$p_{win}$ comes from the **availability model** (`availability.py`): how likely each card the agent needs is to reach it, by every route, before the round ends, and how likely the cards held and arriving are to make the objective's melds. Its design and the evidence for it are in `bayesian_agent_theory.md`, Section 4; there it is the decision method shared by the `ProbabilisticAgent`, `OpenHandAgent` and `BayesianAgent`, which differ only in their belief about where the cards are. The `ProbabilisticAgent` uses the counting-only belief (`belief_state.py`).

### 2.1 How long the round lasts (`turns_left`)
$P(k)$, the chance of exactly $k$ more turns this round, is read from a table measured from simulated games (`measure_availability.py`, saved in `availability_params.json`), by number of players, round and circuits already played. There is no optimism setting.

### 2.2 The chance of getting each card (`Availability`)
In each turn, a card $c$ the agent needs can arrive by four routes. With $e_\ell(c)$ the belief's expected copies of $c$ in place $\ell$ and $S$ the stock size:
* **Upstream discard.** The player before the agent discards one of their hand plus their draw; the agent sees it first. The chance it is $c$:
$$q_{up}(c) = \frac{w_u(c)}{\sum_{c'} w_u(c')}, \qquad w_j(c) = \Big(e_j(c) + \frac{e_{stock}(c)}{S}\Big)\,\kappa_j(c)$$
$\kappa_j(c)$ is how likely opponent $j$ is to let $c$ go. With the counting-only belief nothing is known of their targets, so $\kappa = 1$ and the discard is a random unseen card. Cards an opponent is known to hold (picked up, not discarded or laid) are not counted as discardable.
* **Stock draw,** when the upstream discard isn't one it wants: $q_{stock}(c) = \big(1 - \sum_{c' \text{ wanted}} q_{up}(c')\big)\, e_{stock}(c)/S$.
* **May-I discard,** from each other opponent $j$, while the agent isn't down and has May-Is left: $q_j(c)$ (as for $q_{up}$) times the chance the active player declines it ($1 - \alpha$) and each eligible player ahead of the agent in the May-I queue passes ($1 - \beta$ each). $\alpha$ and $\beta$ are measured rates, by round.
* **The May-I's stock card:** each May-I also draws a blind stock card, which may be one it needs.

Over $k$ turns, the expected copies of $c$ to arrive are $R_k(c) = k\,(q_{up} + q_{stock}) + m_k\,(q_{may} + \text{its stock card})$, where $m_k$ stops the May-I chances once the agent's May-Is run out. Each copy arrives independently with chance $\pi_k(c) = 1 - e^{-R_k(c)/a(c)}$, where $a(c)$ is the copies still to be had. A card the hand under evaluation gains in a look-ahead is no longer to be had, and one it drops goes to the discard pile, so it doesn't become available again.

### 2.3 Completing the objective (`_allocate_seeds`)
Players switch to whichever melds come together, so **every meld the cards could make counts**, not one planned meld per requirement:
* **Runs:** in each suit, the number of separate 4-card runs among the cards held or arriving (each present independently), worked out exactly position by position; the suits are then combined.
* **Sets:** for each rank, the chance of holding at least 3 copies; the ranks are then combined.

$$p_{win} = \sum_k P(k)\; P_k(\text{enough sets})\; P_k(\text{enough runs})$$
Sets and runs are treated as independent (slightly optimistic, as they can't share a card). $P_k$ is 0 for any $k$ too short to gain the cards the plan below still needs: one card per turn, plus two per May-I.

**The plan** (which cards are meant for melds, so the rest is deadwood, $D$) is chosen greedily: the seed (partial meld) with the best average chance over the turns left, its cards set aside, and so on until the objective's melds are covered. The copies still to be had are counted from the whole hand, so a card set aside for one meld isn't drawable for the next.

A May-I is evaluated with one extra turn: its blind stock card is one more chance.

### 2.4 Previous: the horizon model (commit `350d24d` and earlier)
* **Draws left:** $H = \max(\text{min\_horizon},\ \text{expected round length} - \text{circuits played})$, with the round length a setting (`expected_horizon_3p/4p`).
* **Odds:** each card drawn from all unseen cards over $H$ draws (hypergeometric, and inclusion–exclusion for runs). Only stock draws counted.
* **Melds:** one planned seed per requirement, chosen greedily, $p_{win} = \prod P_{seed} \times 0.01^{\text{melds with no seed}}$.
* **Its problem:** far too pessimistic (Section 6). Its best horizon, 25 circuits, was more than double the real average round (10.9 with 4 players): an optimism dial standing in for the discard routes and the flexibility of melds. A rescaling couldn't fix the shape of the error.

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
| `risk_weight` | 1.0 | Caution: weight on the agent's own penalty. |
| `undown_threat` | 0.02 | Per-turn threat from an opponent who isn't down. |
| `threat_scale` ($\theta$) | 1.0 | Multiplies the threat from a down opponent (0 = only an empty hand is a threat). |
| `survival_weight` ($\sigma$) | 1.0 | Share of the deadwood turns the agent must survive to go out (0 = completing the objective counts as going out). |
| `objective_first`, `pickup_ratio`, `may_i_ratio` | off, 1.1, 1.5 | Objective-first mode. |

`tune_probabilistic.py` sweeps these settings on matched deals against `HeuristicAgent`s. The availability model's parameters are measured, not tuned (`measure_availability.py`).

---

## 6. Evidence so far (4 players, matched deals, point difference: lower is better)

### The availability model
**Calibration** (400 games, seeds 60000–60399; the parameters were measured on seeds 70000 on). At the start of each of the agent's turns, while it didn't yet hold the objective, its $p_{win}$ was compared with whether it went on to hold the objective that round (25,472 predictions):

| Model | Average predicted | Actually completed | Brier (lower is better) | AUC |
| :--- | :--- | :--- | :--- | :--- |
| Horizon model, horizon 10.9 | 8.5% | 53% | 0.424 | 0.75 |
| Horizon model, horizon 25 | 31.6% | 53% | 0.274 | 0.74 |
| Availability model, planned melds only | 21% | 53% | 0.317 | 0.74 |
| **Availability model, any meld** | **52%** | **53%** | **0.190** | **0.78** |

In every band from 20% to 80% the actual rate is within 5 points of the prediction; by stage of the round within 4 points, and by round within 10. (AUC: the chance a hand that went on to complete was rated above one that didn't.)

**Play** (800 games, seeds 52000–52799, against the horizon model at horizon 25):

| Seat 0 | Game win | vs HeuristicAgent | vs horizon model |
| :--- | :--- | :--- | :--- |
| HeuristicAgent (control) | 25.5% | 0 | |
| Horizon model, horizon 25 | 23.1% | −9.6 ± 12.1 | 0 |
| **Availability model** | **37.5%** | **−53.2 ± 11.7** | **−43.6 ± 11.0** |

Nothing was tuned for this: the threat and survival settings are still at their defaults, which were chosen with the horizon model.

### Earlier results (horizon model)
The results below were all with the horizon model, so they describe settings tuned around its errors and need re-running with the availability model.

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
* **Still to do:** re-run with the availability model.

### Objective-first results (400 games, horizon sweep)
* Best: horizon 15, pickup 1.05, May-I 1.2. About level with EV mode at horizon 25.
* May-I ratio 1.0 (call whenever the chance improves at all) is disastrous: about 90 points per game worse.

---

# BayesianAgent

See `bayesian_agent_theory.md`.
