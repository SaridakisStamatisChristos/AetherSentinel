# Cross-world generalization — successor research directive

Frozen reference: v1.0 main merge 95cc61495e1adb545941c3076d37b560ea6cc332. Work only on research/cross-world-generalization; no merge without approval. Python 3.13/3.14, CPU-only, standard library. Prior qualified experiments remain intact.

## Research objectives

1. A single organism and interaction API rather than a specialized learner per environment.
2. Transfer knowledge across environments while detecting and recovering from negative transfer.
3. Learn representations and temporal architecture without access to hidden state or task identity.
4. Integrate causal experimentation, curiosity, planning, structural inheritance, learned communication, ecological resources and metacognitive control into one lifecycle.
5. Preserve portable state and demonstrate continued learning in held-out worlds.
6. Establish repeatable qualification with independent seed ranges, randomized controls, ablations, and explicit failures.

"Unrestricted" cannot mean a theorem of success in every arbitrary environment: indistinguishable histories may require opposite actions, and a finite resource budget limits what can be learned. The engineering goal is a pluggable environment contract without learner-side task branching, progressively expanding supported observation/action/reward and interaction modalities. No universal-performance or AGI claim.

## Campaigns

| Gate | Objective | Status |
|---|---|---|
| U1 | Common interface, bounded shared memory, historical adapters, novel action vocabulary | Qualified baseline |
| U2 | Transfer calibration, temporal model selection, planning, active curiosity, portable agent state | Qualified baseline |
| U3 | Learned compositional representations, relational/symbolic transfer, context drift and more heterogeneous held-out worlds | Qualified baseline |
| U4 | Causal discovery/confirmation with feedback and online structural architecture adaptation | Qualified baseline |
| U5 | Unified multi-agent/ecological participation, communication and resource costs | Qualified baseline |
| U6 | Unified in-flight checkpoint/recovery and bounded compute accounting | Qualified baseline |
| U7 | Prospective held-out suites, adversarial qualification, negative evidence and scoped release | Qualified baseline |

## U1/U2 protocol

One CognitiveAgent visits a source bandit, related bandit, reversed-action bandit, delayed partially observable task, chain, novel variable-action fractional-reward task and null bandit. The learner receives a Percept (opaque symbol and available actions), then an Outcome (bounded reward and next percept or terminal). Existing worlds are wrapped using their public observations. No world name, identity or hidden parameters enter the learner. The runner explicitly marks a world boundary; this is not autonomous task-boundary discovery.

The agent stores bounded recent events at three history depths, chooses the depth by prequential joint prediction error plus a complexity penalty, plans with empirical finite-horizon Bellman recursion, explores by information gain or uniform randomized intervention, and mixes prior cross-world knowledge into the current local model with bounded equivalent sample strength and error-based attenuation, rejecting unsupported prior predictions after sufficient adverse target evidence. Planning limits recursive action evaluations to 128 per root action and eight continuation branches per node; omitted successor mass receives zero continuation value. These approximate bounds trade optimality for CPU tractability. Reward uncertainty for nonbinary outcomes uses a count heuristic. Predictive confidence is sample-count based, not a calibrated probability. The finite Bayesian binary model is misspecified in some worlds. The prior has no world identity and is matched by exact observed symbols/actions; semantic aliasing may cause negative transfer. The prior is frozen during each world and incorporated at the boundary. Local memory capacity limits what is retained; no lifelong unbounded recall.

Compare one persistent agent with the identical agent disabling cross-world memory and a uniform random policy. Measure first 50, second half and all-step reward and prediction error. Delayed and chain rewards are per interaction, not per episode. Four primary seeds and four disjoint replication seeds starting at 50000. The novel task has a new action vocabulary, variable legal actions and fractional rewards. This is a finite discrete interface, not unrestricted continuous, text, visual, or multi-agent input. Exact agent-only replay is tested at world boundaries; whole-world and mid-interaction state are not yet integrated.

No scientific superiority gate is asserted before measured evidence. A failed transfer or a random-policy win remains valid negative evidence. U3 is described in CROSS_WORLD_U3.md. U4 is described in CROSS_WORLD_U4.md. U5 is described in CROSS_WORLD_U5.md. U6 is described in CROSS_WORLD_U6.md. U7 is described in CROSS_WORLD_U7.md; the scoped candidate has passed both full CI workflows. See CROSS_WORLD_FINAL_RESULTS.md.
