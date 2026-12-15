# Phase IV — learned dynamics and structural evolution

Predecessor e500fd9e714b76a7af0a3eb2b940f57ed18f6212 qualified in push run 49490077379 and PR run 49490083130.

## D: learned transition dynamics

Randomly permuted observation labels and per-state action directions hide path topology. Collect 600 randomly selected one-step transitions with random nonterminal resets. Fit empirical joint distributions over next state, reward and termination. Finite-horizon Bellman recursion uses only those distributions, with discount 0.95 and unknown state-action pairs assigned zero return. Frozen evaluation compares horizon eight, horizon one, and random action selection from the same start, 40 episodes per agent and 12 steps per episode. Null world removes action dependence. Reset access is an engineered data collection privilege, not autonomous exploration; this is a finite fully observable model, not general POMDP planning. The horizon comparison uses different computational effort by design; it is not a matched-compute performance claim.

## H: structural evolution

A genome is a variable-size finite-state Mealy controller with two input-conditioned output/transition pairs per node. Begin from one-state founders. Mutations change outputs, redirect edges, add nodes with incoming connections, or delete nodes with repaired references. Selection ranks previous-bit prediction accuracy, then smaller size, then deterministic candidate ID. No gradient updates or target solution are supplied to search. Fitness is engineered, and the task, grammar, mutation operators and selection are human-designed. Compare to independent random architecture search with the same candidate count, stream lengths and maximum size. Per seed, 16 founders plus 25 generations of 16 candidates = 416 evaluations per arm. Every candidate, genome, parent and operation is retained. Holdout streams use a different deterministic seed and longer sequences; never used for selection. Random search may win; the experiment reports both without making superiority a gate. Test smoke checks require actual learned memory behavior and valid lineage, not dominance.

No subjective consciousness claim. Remaining: recurrent learned sensory dynamics, integrated cognitive lifecycle, evolution under changing tasks and resource costs, social interaction and independent qualification.
