# Phase II — temporal prediction and causal experiments

Baseline checkpoint 123862d67042588b91dcf4ee4b41af252bcad567 passed all four matrix jobs in run 49485593725 and push run 49485578645. The prior checkpoint failed; it is not the qualification reference.

The new world has a first-stage observed binary cue and second-stage occluded cue. The first action affects a latent latch. Reward arrives only after the second action. In the structured world a matching first action and opposite second action yield probability 0.9, otherwise 0.1. In the null world outcomes are independent of actions. Learners see only the sensor and reward. Temporal learner predicts terminal return from bounded history; a context-zero ablation uses the same algorithm with no prior observations. This is a finite episodic predictor, not yet learned representations or a general multi-step dynamics model. The first-stage value averages the current continuation policy and is not an optimal planning guarantee.

Causal proposals enumerate four observed cue/first-action strata and select a directional second-action contrast from randomized training trials. A separate holdout stream tests the selected contrast with one-sided Hoeffding lower bounds and an effect threshold of 0.1. The bound assumes independent holdout trials; selection never accesses holdout. This only tests a finite predefined hypothesis family. Non-confirmation is not evidence that an effect is exactly zero.

Qualification: paired seeds, 3000 episodes per learner for each world, final-half reward and Brier scores; 2000 randomized trials each for train and holdout. Smoke gates on 12 fixed seeds are engineering regressions, not independent publication evidence. Raw seed summaries are archived by CI. Do not interpret learning as consciousness.

Remaining: learned sensory representations, richer stateful dynamics and planning, adaptive intervention selection, prospective statistical replication, curiosity, functional self-model, evolution and social interaction.
