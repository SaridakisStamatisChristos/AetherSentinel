# Master research directive v0.1

## Principle

Design the environment and testable learning mechanisms, rather than scripting cognitive milestones. Do not equate any scalar with consciousness. Preserve historical source and negative evidence.

## Campaigns

| ID | Objective | Qualification gate |
|---|---|---|
| A | Deterministic simulation kernel | exact seeded replay; bounded resources; archived source checksum |
| B | Sensor and action interface | hidden state never passed to agent; noise and action counterfactual controls |
| C | Episodic and associative memory | bounded retention; correct eviction; value-sensitive recall |
| D | Predictive world modeling | out-of-sample/prequential scoring; non-learning and noise controls; later multi-step worlds |
| E | Hypothesis formation and falsification | explicit alternatives; randomized interventions; holdout and uncertainty |
| F | Intrinsic motivation | reward-independent exploration and ablations |
| G | Functional self-model | calibration; knowledge-boundary and competence prediction |
| H | Evolvable architectures | inherited variation; selection; matched compute; lineage |
| I | Multi-organism interaction | learned communication and cooperation under controls |
| J | Scientific qualification | preregistered tests, replication, artifacts and limitations |

Initial implementation covers the first small-world kernel, sensor, bounded memory and one-step predictor. No campaign is fully certified until relevant tests and CI evidence exist; D–J require broader work.

## Initial experiment protocol

20 independent paired seeds, 2000 steps each, last 1000 steps for tail summaries. Learner uses epsilon-greedy selection and smoothed empirical outcome probabilities; non-learning baseline uses uniform actions and 0.5 prediction. Both see matching exogenous random streams. Main environment has an action-dependent success probability of 0.9 vs 0.1 with a 10% noisy cue. Null environment has probability 0.5 independent of action. The benchmark reports mean paired reward and Brier differences and seed-level outcomes. CI checks deterministic minimum effects as smoke tests, not statistical proof. No claims of causal discovery, architecture emergence or consciousness.
