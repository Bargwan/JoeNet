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
| $\varepsilon$ | Chance an open run end grows in one player's turn (measured, Section 2.5). |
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
* **Upstream discard.** The player before the agent discards a card; the agent sees it first. On a turn they draw from the stock (they don't take the top discard, chance $1 - \alpha$) they throw back the card they drew with the measured chance $d$ (`drawn_discard_rate`, by round and whether they are down: 0.27–0.50 while not down, against about 0.08 for any one card already in hand); otherwise they let go of a card from their hand. The chance it is $c$:
$$q_j(c) = b\,\frac{e_{stock}(c)}{\sum_{c'} e_{stock}(c')} + (1 - b)\,\frac{e_j(c)\,\kappa_j(c)}{\sum_{c'} e_j(c')\,\kappa_j(c')}, \qquad b = (1 - \alpha)\,d$$
$\kappa_j(c)$ is how likely opponent $j$ is to let $c$ go from their hand. With the counting-only belief nothing is known of their targets, so $\kappa = 1$, and both parts are in proportion to the unseen cards: the discard is a random unseen card, whatever $b$ is. Cards an opponent is known to hold (picked up, not discarded or laid) are not counted as discardable.
* **The agent's own pickup.** It takes the upstream discard only if it would: $t(c) = 1$ when taking $c$ raises $p_{win}$ more than a stock draw would, $p_{win}(\text{hand} + c) > p_{win}(\text{hand, one more turn})$, judged once per view for the cards that fit a partial meld (and only while the hand under evaluation still wants them). The upstream route is then $t(c)\,q_{up}(c)$. This predicts the agent's real pickups well (AUC 0.90, about the right number). Previously it was taken to take every wanted card, which counted three times too many pickups and a third of the stock draws; counting hid that, but a truth belief inherited all of it (Section 6).
* **Stock draw,** when it doesn't take the upstream discard: $q_{stock}(c) = \big(1 - \sum_{c'} t(c')\, q_{up}(c')\big)\, e_{stock}(c)/S$.
* **May-I discard,** from each other opponent $j$, while the agent isn't down and has May-Is left: $q_j(c)$ (as for $q_{up}$) times the chance the active player declines it ($1 - \alpha$) and each eligible player ahead of the agent in the May-I queue passes ($1 - \beta$ each). $\alpha$ and $\beta$ are measured rates, by round.
* **The May-I's stock card:** each May-I also draws a blind stock card, which may be one it needs.

Over $k$ turns, the expected copies of $c$ to arrive are $R_k(c) = k\,(t\,q_{up} + q_{stock}) + m_k\,(q_{may} + \text{its stock card})$, where $m_k$ stops the May-I chances once the agent's May-Is run out. Each copy arrives independently with chance $\pi_k(c) = 1 - e^{-R_k(c)/a(c)}$, where $a(c)$ is the copies still to be had. A card the hand under evaluation gains in a look-ahead is no longer to be had, and one it drops goes to the discard pile, so it doesn't become available again.

### 2.3 Completing the objective (`_allocate_seeds`)
Players switch to whichever melds come together, so **every meld the cards could make counts**, not one planned meld per requirement:
* **Runs:** in each suit, the number of separate 4-card runs among the cards held or arriving (each present independently), worked out exactly position by position; the suits are then combined.
* **Sets:** for each rank, the chance of holding at least 3 copies; the ranks are then combined.

$$p_{win} = \sum_k P(k)\; P_k(\text{enough sets})\; P_k(\text{enough runs})$$
Sets and runs are treated as independent (slightly optimistic, as they can't share a card). $P_k$ is 0 for any $k$ too short to gain the cards the plan below still needs: one card per turn, plus two per May-I.

**The plan** (which cards are meant for melds, so the rest is deadwood, $D$) is chosen greedily: the seed (partial meld) with the best average chance over the turns left, its cards set aside, and so on until the objective's melds are covered. The copies still to be had are counted from the whole hand, so a card set aside for one meld isn't drawable for the next. An exhaustive search for the plan with the best joint chance was tried and didn't help (Section 6).

A May-I is evaluated with one extra turn: its blind stock card is one more chance.

### 2.4 Previous: the horizon model (commit `350d24d` and earlier)
* **Draws left:** $H = \max(\text{min\_horizon},\ \text{expected round length} - \text{circuits played})$, with the round length a setting (`expected_horizon_3p/4p`).
* **Odds:** each card drawn from all unseen cards over $H$ draws (hypergeometric, and inclusion–exclusion for runs). Only stock draws counted.
* **Melds:** one planned seed per requirement, chosen greedily, $p_{win} = \prod P_{seed} \times 0.01^{\text{melds with no seed}}$.
* **Its problem:** far too pessimistic (Section 6). Its best horizon, 25 circuits, was more than double the real average round (10.9 with 4 players): an optimism dial standing in for the discard routes and the flexibility of melds. A rescaling couldn't fix the shape of the error.

### 2.5 Opponent threat (`_calculate_avalanche_threat`, `_unlock_threat`)
$p_{lose}$ is the chance some opponent goes out on their next turn:
$$p_{lose} = 1 - \prod_{\text{opponents}} (1 - t), \quad \text{clipped to } [0.01, 0.99]$$
An opponent who isn't down: $t = $ `undown_threat` (0.065, tuned; Section 6).

**A down opponent** holding $h$ cards goes out if they can place $h$ of their $h + 1$ cards (their hand plus the card they take) and discard the last. The cards they hold weren't placeable when they last played (they would have placed them), so they become placeable only as the table changes. On a table of sets only, that can't happen; on runs, each extension exposes the next card along (the "avalanche").

* **Their take:** two looks at a placeable card, the upstream discard and then the stock, each placeable with chance $k$ (the share of unseen cards that are Key Cards): $k_2 = 1 - (1 - k)^2$.
* **Unlocked held cards:** an open run end grows in a player's turn with measured chance $\varepsilon$ (`run_end_rate`, 2–4% by round). For each open end, $c_e$ is the card that fits it now and $c_e^{+}$ the one after. Turns since the opponent last played ($T_{past}$) may have exposed $c_e$; turns before they play again ($T_{next}$) may expose $c_e^{+}$. Both counts come from the seating, so no history is needed. With $e_j(c)$ the belief's expected copies of $c$ in their hand, the number of held cards unlocked, $X$, is Poisson with mean
$$\lambda_j = \varepsilon \sum_e \Big(T_{past}\, e_j(c_e) + T_{next}\, e_j(c_e^{+})\Big)$$
* **Chain:** each run card they place opens the next, which they hold with chance $\rho_j$ (the average $e_j(c_e^{+})$); a chain of $m$ more cards has chance $\rho_j^m$ ($C$ below).

$$t_j = k_2 \cdot P(X + C \ge h - 1) \;+\; (1 - k_2) \cdot P(X + C \ge h)$$
(with no chain unless something is placed). With one card, $t = 1 - (1 - k_2)\,e^{-\lambda_j}$; with only sets on the table, $t = k_2$ for one card and 0 for more.

**Calibration** (400 games, seeds 60000–60399; 22,475 predictions of down opponents going out on their next turn):

| Opponent's cards $h$ | Actual | Previous ($\theta = 1$) | Current |
| :--- | :--- | :--- | :--- |
| 1 | 41.2% | 40.4% | 41.0% |
| 2 | 4.5% | 15.4% | 1.7% |
| 3 | 1.4% | 5.9% | 0.2% |
| 4 | 0.5% | 2.1% | 0.1% |

Brier: current 0.048, previous 0.055, no threat at all ($\theta = 0$) 0.079.

**Previous ($\theta$):** each held card was treated as placeable with chance $k$ too, $t = \min(1, \theta[(h+1)k^h(1-k) + k^{h+1}])$, so the threat from 2 or more cards was far too high; `threat_scale` ($\theta$) only rescaled it. Before that (L5): $t = k \cdot (h/U)^{h-1}$, which made 2 or more cards almost harmless.

**Constraints:**
* The avalanche from 2 or more cards is still understated (1.7% predicted, 4.5% actual at 2 cards). The likeliest missing route: new melds laid when another player goes down, which can unlock held cards on sets as well as runs.
* Both looks are treated as equally likely to fit. When the agent is the opponent's upstream player, the discard is the agent's own choice: the defensive discard (`bayesian_agent_theory.md`, stage 5).

### 2.6 Going out
After completing the objective, every deadwood card needs one more turn to be discarded, and the agent must survive each of those turns:
$$p_{out} = p_{win} \times (1 - p_{lose})^{\sigma D}$$

* **Previous (L4):** $p_{out}$ did not exist. Completing the objective earned the full reward, but the deadwood was still counted as at risk (Section 3).

**$\sigma = 0$ is not the previous version.** It sets $p_{out} = p_{win}$, which also removes the deadwood from $\text{Penalty}_{later}$ in Section 3. The agent then stops caring about deadwood once the objective looks complete, which plays badly (Section 6).

**Constraint:** $(1 - p_{lose})^{D}$ assumes deadwood can only leave by one discard per turn and that $p_{lose}$ stays fixed. In practice deadwood can become placeable as the table grows (cards placeable one after another are already left out of $D$), and $p_{lose}$ changes every turn. It also uses the threat from 2.5, so any error there is compounded here.

**Deadwood unlocked by others (`_deadwood_unlocked`).** Deadwood that other players' run extensions make placeable needs no discard turn. A deadwood card $g$ places beyond a run end (not counting gap cards the agent holds) needs the end to grow $g$ times; during the roughly $(N-1)\,D$ turns others take while the agent sheds its deadwood, that has chance $P_g = P(\text{Poisson}(\varepsilon (N-1) D) \ge g)$. Then $D_{eff} = D - \sum P_g$ replaces $D$ in $p_{out}$:
$$p_{out} = p_{win} \times (1 - p_{lose})^{\sigma D_{eff}}$$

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
  * **Last one up** (`last_up_wait`, default 3): once every opponent is down, it waits at most this many circuits more, then goes down in the best way whatever the EV says. Waiting keeps the table locked, and when the opponents' last cards can only go on melds it holds, the EV says wait on every turn: in a live game a Hard bot sat on its objective for 45 circuits that way, and the round could only end at the engine's cap.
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
| `undown_threat` | 0.065 | Per-turn threat from an opponent who isn't down (tuned; Section 6). |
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

Nothing was tuned for this: the threat and survival settings were still at their horizon-model defaults (since tuned; see the settings sweep below).

### The unlock threat (800 games, seeds 52000–52799)

| Seat 0 | Game win | vs HeuristicAgent | vs $\theta = 1$ |
| :--- | :--- | :--- | :--- |
| Availability model, $\theta = 1$ | 35.4% | −51.8 ± 11.7 | 0 |
| $\theta = 0$ (no threat from down opponents) | 37.1% | −61.1 ± 11.4 | −9.3 ± 9.1 |
| **Unlock threat** | **37.8%** | **−62.6 ± 11.5** | **−10.8 ± 8.7** |

The unlock threat is now the only threat from down opponents; `threat_scale` is gone. It plays about as well as ignoring down opponents altogether, but is well calibrated rather than blind (Section 2.5).

**Deadwood unlocked by others** (Section 2.6; same deals): 2.7 ± 8.9 points per game better than without it (game win 38.4%), within noise. Run ends grow in only 2–4% of turns, so the cards it counts are rare. Kept for consistency with the threat, which uses the same rate.

### Settings sweep with the availability model
One setting at a time, against the defaults then (risk 1, $\sigma = 1$, `undown_threat` 0.02). Screens of 400 games (seeds 9000–9399; the higher threat values on 9400–9799), then a confirmation on 800 fresh games (seeds 10000–10799). "vs defaults" is matched; positive is worse.

| Setting | vs defaults | Verdict |
| :--- | :--- | :--- |
| `risk_weight` 0.5 / 0.75 / 1.25 / 1.5 | +6.1 / −3.6 / −3.8 / −3.8 (± 11–14) | No measurable effect; kept at 1. |
| $\sigma$ 0.5 / 0.75 / 1.25 | +25.4 / +8.9 / +1.8 (± 13–14) | Below 1 hurts; 1.25 level; kept at 1. |
| `undown_threat` 0 / 0.01 / 0.05 | +60.3 / +23.7 / −25.3 (± 13–14) | At 0 the agent is no better than the HeuristicAgent. |
| `undown_threat` 0.05 / 0.08 / 0.12 / 0.2 | −22.5 / −24.3 / −11.2 / +34.8 (± 15) | Best between 0.05 and 0.08. |

**Confirmation** (800 games, seeds 10000–10799):

| `undown_threat` | Game win | vs HeuristicAgent | vs 0.02 |
| :--- | :--- | :--- | :--- |
| 0.02 (previous default) | 41.0% | −66.3 ± 11.2 | 0 |
| 0.05 | 43.8% | −82.9 ± 11.3 | −16.6 ± 10.3 |
| **0.065 (new default)** | **49.4%** | **−88.3 ± 11.3** | **−22.0 ± 10.3** |
| 0.08 | 48.0% | −87.2 ± 11.2 | −20.8 ± 10.4 |

* **`undown_threat` is the setting that matters**, and the old result reversed: with the horizon model ignoring the threat was best; with the availability model's sharper $p_{win}$, the agent needs a real sense that undown opponents can go down and out, or it holds deadwood too long. 0.065 is the middle of the best range; 0.05–0.08 are within noise of each other.
* The HeuristicAgent control won 23.4% (an even share is 25%); the agent wins almost half its games.

### Re-measured availability parameters
The parameters had been measured with the horizon-model agent. Re-measured with the current agent (400 games each at 3 and 4 players, seeds 70000 on, the same deals): rounds are 5–12% shorter (4 players, turns left at the start of a round: 13.1 → 12.2 in round 1, 13.9 → 12.3 in round 6), and the HeuristicAgents take the discard 1–3 points more often; May-I and run-end rates are unchanged. A second pass, with the agent using the new values, moved nothing beyond noise (turns left within 0.3, rates within 0.01), so the table has settled.

**Play** (800 matched games, seeds 14000–14799): the new table against the old, +8.2 ± 9.3 (within noise; game win 46.4% vs 50.5%). Since `undown_threat` was tuned with the old table, it was re-checked with the new one (400 games, seeds 15000–15399): 0.065 is still best (0.04 / 0.05 / 0.08: +4.4 / +7.0 / +6.9, all ± 14; 0.065 at −80.3 ± 15.5 vs the HeuristicAgent, game win 53.2%). The new table is kept, as it describes the agent that uses it.

The shorter rounds don't test the theory that smarter players shorten rounds by getting out of each other's way: only seat 0 changed, and it simply goes out sooner. That needs smart agents in every seat.

### The agent's own pickups in the availability model
A per-card arrival check (120 games, seeds 60000–60119): for every card the agent wanted, the predicted chance a copy arrives within the turns it actually got, against whether one did. Opponents' discards of wanted cards were predicted well (22,024 expected, 23,448 actual), but the agent took only a third of them (7,827), where the model assumed all; so it expected 2.8 times too many upstream pickups and a third of the stock draws. Counting spread the error over every card; the truth belief put it on cards in the upstream hand (predicted 0.32, actual 0.09) and in the stock (0.13 against 0.23), which is why knowing locations made predictions and play worse.

What decides the agent's pickups (200 games, seeds 60000–60199): a planned card is taken 98% of the time, another partial meld's card 61% (needing 1 more) down to 19% (needing 3), an unwanted card 2%. The $p_{win}$ gain of taking it explains all of these (AUC 0.90 against 0.82 for the categories), so the model now uses that gain (Section 2.2). With it, the routes match (upstream pickups 8,682 expected, 7,941 actual; stock draws 17% short) and $p_{win}$ is better calibrated for every belief (Brier: counting 0.173 → 0.165, truth 0.206 → 0.187); truth now ranks hands as well as counting (AUC 0.724 against 0.727).

**Play** (800 matched games, seeds 18000–18799): −2.0 ± 10.0 points per game against the previous rule (no difference), at twice the time per game (23.6 s against 10.9 s), mostly from working out the take mask for every look-ahead view. Kept, as the belief experiments need it.

**Still open:** May-I discards are still counted about twice too often (its rule is unchanged), and $p_{win}$ is still 11 points low (0.67 against 0.78) although per-card arrivals are right on average, so the gap is in how arrivals combine into melds.

### Opponents throwing back their draw
Truth with locations only still played worse than counting after the pickup rule (+11.0 ± 10.3 points per game, 800 matched games, seeds 17000–17799). An ablation, truth in one part of the belief at a time and counting elsewhere, put the whole loss on where cards are (the availability model); truth in the stock-draw value (+6.0 ± 8.1), the reward (+1.3 ± 8.5) and the threat (+2.4 ± 5.5) made no clear difference.

The per-card arrival check, now predicting after the agent's pickup (it had predicted before it, so the top discard could arrive uncounted, and it counted one turn short), split by where the card was and by route (120 games, seeds 30000–30119), showed why: a card in the stock often reaches the agent through an opponent who draws it and throws it straight back (1,791 upstream and 1,785 May-I arrivals, against 524 and 838 expected by truth). HeuristicAgents throw back their draw 27–50% of the time while not down (45–56% once down), where the model gave the drawn card the same chance as any card in their hand (about 8%). Counting can't tell the stock from a hand, so the error cancelled out for it; truth put it on the cards whose place it knew. The rate is now measured (`drawn_discard_rate`) and used (Section 2.2).

With it (same games): truth's arrivals for cards in the stock are right (0.216 predicted, 0.217 actual; before 0.193), its $p_{win}$ Brier improves from 0.187 to 0.172 (counting 0.164) and it ranks hands slightly better than counting (AUC 0.729 against 0.726). **Play** (800 matched games, seeds 17000–17799): truth with locations only against counting +0.9 ± 10.4 (was +11.0), full truth +6.3 ± 10.1 (was +13.6); the counting agent against itself before the change +3.0 ± 4.1 (its formula is the same up to rounding, which can flip which of two equally good partial melds the plan keeps).

**The May-I rule, tried and set aside.** Counting a May-I only for the cards the agent's own May-I rule would call for (as for pickups) predicts its calls well (agreement 95.5%, 1,250 predicted, 1,218 actual) and removes the over-count, but made the agent play worse (+14.6 ± 10.6 points per game, 800 matched games) and slower (36 s per game), and truth still lost (+11.0 ± 10.5): with the over-count gone, the shared underestimate of $p_{win}$ (0.62 against 0.75) grew. It waits until that underestimate is understood.

### Greedy plan check
Is the greedy plan good enough? For 5,514 hands the agent evaluated in 100 games (seeds 11000–11099), every combination of partial melds meeting the objective was listed (about 250 per hand) and ranked by the plan's joint chance (product of the seeds' average chances). Greedy picked a different plan on 18% of hands: 0–4.5% of all-sets or all-runs hands but 24–44% of mixed objectives, where committing to the strongest set first takes a card a run in that suit needed.

Choosing the plan by EV instead is not a fair yardstick: $p_{win}$ counts every meld whatever the plan, so the plan only labels the deadwood, and maximising EV would just call the high cards "planned".

**Play** (400 matched games, seeds 13000–13399), the joint-chance plan (exhaustive search with pruning) against greedy:

| Seat 0 | Game win | vs HeuristicAgent | vs greedy | Time per game |
| :--- | :--- | :--- | :--- | :--- |
| HeuristicAgent (control) | 29.2% | 0 | | 1.2 s |
| **Greedy plan (kept)** | **49.5%** | **−81.1 ± 17.6** | **0** | **10.5 s** |
| Joint-chance plan | 49.5% | −71.8 ± 17.4 | +9.2 ± 13.5 | 21.4 s |

No gain at twice the cost: the different deadwood label rarely changes the card discarded or kept. A better plan would need a different criterion (expected deadwood over the ways the hand could complete), not a wider search.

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
| $\theta = 1$ (then the default) | +2.9 | −17.8 | −17.9 |

* **Best: $\theta = 0$, $\sigma = 1$.** That is 23.4 ± 5.8 points per game better than the current agent, and level with the previous maths. In other words, ignore the threat from down opponents (until one has an empty hand), but keep the honest going-out reward.
* **$\sigma = 0$ is bad at every threat level**, for the reason given in 2.6.
* **Any threat from down opponents hurts.** Even $\theta = 0.25$ loses most of the gain. The threat estimate is not just too high; reacting to it at all makes the agent worse. Most likely, the reaction is too defensive: the agent breaks up melds to dump points, or holds back from going down, when opponents are less dangerous than the estimate says.
* **Re-run with the availability model:** done (settings sweep above); its threat for undown opponents now matters most.

### Objective-first results (400 games, horizon sweep)
* Best: horizon 15, pickup 1.05, May-I 1.2. About level with EV mode at horizon 25.
* May-I ratio 1.0 (call whenever the chance improves at all) is disastrous: about 90 points per game worse.

---

# BayesianAgent

See `bayesian_agent_theory.md`.
