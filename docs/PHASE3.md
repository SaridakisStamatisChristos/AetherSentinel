# Phase III — curiosity, abstraction and functional self-evaluation

Predecessor 2344d64709221e05f10162131efda9d6b641b546: push run 49486235678 and PR run 49486241250 both successful. Preserve earlier source and controls.

## Mechanisms

Reward-free exploration chooses sensory probes by expected information gain (predictive entropy minus expected conditional entropy). Predictive-entropy and uniform controls have equal sample budgets. A fixed Bayesian family {0.05,0.5,0.95} is intentionally supplied. A misspecified family experiment uses true rates {0.25,0.5,0.75}; it exposes the limitations of confidence estimates under model mismatch. The system never receives the true channel rates.

Functional self-estimates include predictive probability, confidence, epistemic information gain and expected noise. Abstention uses a fixed threshold, with frozen holdout Brier score, calibration error and selective accuracy/coverage. The held-out samples are the next unused iid draws for each channel, not used to fit the learner. Paired channel streams align training prefixes but adaptive policies consume different sample counts, so holdout draws are not necessarily identical across policies.

Observation abstractions are complete-link clusters of empirically learned action-conditioned sensory response profiles. Opaque labels are randomized; the model is not given latent classes. Evaluate pooled versus per-token predictions on independently generated holdout observations. Unknown tokens return an uninformative probability. This is data-driven finite abstraction, not learned perception of arbitrary sensory streams.

## Qualification

20 seeds, 240 probes per strategy in each of two conditions; 100 held-out draws per channel. Per-seed metrics retained. Tests cover known noise, information gain, abstention, bounded experiment budgets, deterministic replay, incomplete interventions and learned equivalence. Fixed-seed smoke checks are not a publication-level test or evidence of subjective awareness.

Remaining: richer transition dynamics and planning, adaptive intervention selection, representation transfer, robust uncertainty under misspecification, architecture evolution, multi-organism interaction and independent scientific replication.
