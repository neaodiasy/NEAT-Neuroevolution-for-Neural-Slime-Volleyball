# direct_g30 Failure Diagnosis

## Summary

`direct_g30` is a runnable baseline, not a successful SlimeVolley agent. The final 100-episode evaluation is `mean_score = -4.90`, `win_rate = 0.0`, and seed audit 0-199 is `mean_score = -4.88`. The policy usually loses all five points and only occasionally loses by `-4`, so it has not learned a reliable contact/return strategy.

## Why the final topology stayed tiny

- The best genome stayed at 3 nodes for generations 0-16 and reached only 4 nodes at generation 17. This means topology innovation appeared, but selection did not protect or reward larger useful structures strongly enough.
- The v1 config had moderate add rates (`node_add_prob = 0.18`, `conn_add_prob = 0.42`) but nontrivial deletion (`node_delete_prob = 0.05`, `conn_delete_prob = 0.13`). In a low-signal setting where most genomes lose `-5`, smaller networks can survive because added nodes/connections are mostly neutral or harmful before they become coordinated.
- Complexity penalty was small numerically, but still pointed in the wrong direction while the dense reward was too weak to distinguish useful complexification. It should be near-zero until policies can contact/return the ball.
- Species count improved from 1 to 3-4, so speciation was not completely broken. However, innovation was not enough to improve robust score; the robust probe remained near `-5`.
- Best saving was based on v1 fitness with a weak robust term. It did not explicitly select the best genome by robust multi-seed internal-AI score.

## Why activation diversity was limited

- `activation_options` did work: the final best genome has `identity`, `sin`, and `tanh`.
- Diversity was limited because there were almost no hidden nodes. With only three output nodes and one hidden node, activation choice has little room to produce compositional behavior.
- Population-level activation counts were not logged in v1, so we only know best-genome activations. v2 should log both best and population activation distributions.
- Activation mutation rate was plausible but not aggressive enough for a topology that barely grows. v2 increases it and makes hidden-node retention more likely.

## Why mean score stayed around -4.90

- Action mapping, reward sign, controlled side, and observation perspective were checked against SlimeVolley source and are correct: right-side agent is controlled; reward is right-agent perspective; default action space is `MultiBinary(3)` mapped to `[forward, backward, jump]`; observations are mirrored into each agent perspective.
- The main failure is optimization signal. Against full internal AI, random feed-forward policies mostly lose every point, so outcome reward is near-saturated at `-5`.
- Dense shaping in v1 was too weak: contact proxy, positioning, and return proxy were tiny relative to terminal `10 * score`, so policies that slightly delayed losing could dominate without learning ball contact.
- Top-k robust evaluation existed but was weak: it used only `max(3, episodes * 2)` seeds and mixed robust score as a small additive term. It did not choose the saved champion by robust score.
- Constant or low-entropy actions were not penalized strongly enough. v1 logged action summaries per rollout but did not log population collapse metrics or use action entropy/contact descriptors in selection.

## v2 changes implied by this diagnosis

- Increase population and structural exploration; reduce deletion and nearly remove complexity penalty.
- Strengthen dense reward around ball approach, contact proxy, return direction, action entropy, and early-death penalties.
- Use top-k robust multi-seed evaluation as champion selection pressure, not only as a report.
- Add population-level activation and topology logging.
- Add curriculum opponents: noisy/delayed/action-dropout baseline from weak to full internal AI.
- Add novelty/self-play route with behavior descriptors and internal-AI probe, to avoid self-play-only overfitting.
