# Awareness experiments (scratch code)

The scripts behind `bayesian_agent_theory.md`, Section 8. They are experiment code,
kept for the record: not tested, not used by the agents, and several read the hidden
game state. Run from the repository root with
`PYTHONPATH=.:experiments/awareness python experiments/awareness/<script> ...`
(each script's docstring gives its arguments). Result files are not kept.

| Script | What it does |
| :--- | :--- |
| `ablation_effect.py` | Play test: truth in one part of the belief at a time |
| `mayi_rule.patch` | The agent's own May-I rule in the availability model (tried, set aside) |
| `curve_check.py` | Chance of holding the objective within k turns, model against actual |
| `rollout_lib.py` | Rollout policies (behaviour model, HeuristicAgent) and game copies |
| `rollout_study.py`, `study_report.py` | Offline study: truth and counting rollouts for every candidate discard |
| `study_extra.py`, `study_report2.py` | Where each candidate's linking cards really are |
| `study_behaviour.py`, `study_beh_report.py` | The same rollouts with behaviour-model opponents |
| `bayes_belief.py` | The sampled Bayesian belief (Metropolis sampling of deals) |
| `belief_check.py`, `deadwood_check.py` | The belief against the real hands |
| `study_bayes.py`, `study_bayes_report.py` | Rollouts from the belief and from pinned-only deals |
| `study_late.py`, `study_late_report.py` | Late-round study, five arms |
| `late_ev.py`, `ev_vs_rollout.py`, `ev_vs_rollout_report.py` | The EV agents' discards against the rollout choices |
| `shortlist.py`, `shortlist2.py` | Rollouts on the EV agent's top candidates; narrowing in stages |
| `rollout_agent.py`, `rollout_play.py` | The rollout agent and its play test |
| `collector.py` | Opponents' coming melds, stages A–E, and stage D from public information |
