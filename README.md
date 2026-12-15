# AetherSentinel — v2.0.0

Artificial Cognitive Emergence Laboratory — a CPU-only, standard-library research implementation inspired by the archived Sentinel AI prototype.

The project studies measurable adaptive behavior, not subjective consciousness. The original is preserved at `archive/sentinel_original.py` and is never imported by the new runtime.

## Run

Supported Python versions: 3.13 and 3.14 (3.13 minimum). CI qualifies both on Linux and Windows; no external runtime dependencies. Older versions are no longer in the supported matrix.

```sh
python -m unittest discover -s tests -v
python -m sentinel --steps 2000 --seeds 20
python -m sentinel.phase2 --episodes 3000 --seeds 20
python -m sentinel.phase3 --seeds 20 --steps 240
python -m sentinel.phase4 --seeds 12
python -m sentinel.phase5 --seeds 12 --rounds 8000 --steps 800
python -m sentinel.phase6 --seeds 12
python -m sentinel.phase7 --seeds 12
python -m sentinel.phase8 --seeds 4
python -m sentinel.phase9 --seeds 8 --steps 200
```

The experiment compares an online adaptive contextual learner with a randomized non-learning baseline on matched exogenous random streams. A null world has no action-dependent reward. Prediction scores are prequential (prediction before observing the result). Each seed produces raw results; no performance claim is made without executing the experiment.

## Research boundaries

The initial environment is a deliberately small contextual bandit. The learner is supplied a sensor, actions, a memory representation and an exploration algorithm. It is not a blank-slate intelligence, a self-modifying agent, or an implementation of consciousness. Later phases provide bounded experiments in these capabilities; they are not one general-purpose cognitive organism.

See [research directive](docs/RESEARCH.md) and [continuation](docs/CONTINUATION.md).

Phase II introduces a delayed-reward world, temporal memory ablation and randomized causal confirmation. See [protocol and limitations](docs/PHASE2.md).

Phase III adds reward-free curiosity, sensory abstraction, confidence calibration and a misspecification control. See [protocol and limitations](docs/PHASE3.md).

Phase IV learns transition dynamics for planning and evolves bounded finite-state controller structures. See [protocol and limitations](docs/PHASE4.md).

Phase V adds decentralized communication and an integrated online cognitive lifecycle. See [protocol and limitations](docs/PHASE5.md).

Phase VI adds bounded adaptive transition memory, a changing environment, JSON session persistence and replication. See [protocol and limitations](docs/PHASE6.md) and [qualification ledger](docs/qualification.json).

Phase VII connects learned representation, causal confirmation and evolved control in a shared experimental lifecycle. See [protocol and limitations](docs/PHASE7.md).

Phase VIII adds persistent populations, information-seeking probes, inherited controller changes and learned social signaling. See [protocol and limitations](docs/PHASE8.md).

Phase IX adds resource-constrained demographic evolution, local curiosity and reproducible ecology checkpoints. See [protocol and limitations](docs/PHASE9.md).

Phase X adds an executable evidence audit and reconciles the measured results. See [measured results](docs/RESULTS.md) and [release scope](docs/RELEASE_SCOPE.md). After extracting a complete CI evidence archive, run `python -m sentinel.evidence <directory>` to check its integrity and ecological trace accounting.

## License

[MIT](LICENSE).

## Cross-world cognitive architecture

The v2 architecture introduces a common environment contract, persistent transfer memory and a single adaptive decision architecture. Run `python -m sentinel.universal.experiment --seeds 4`. See [directive and limitations](docs/CROSS_WORLD_DIRECTIVE.md) and [continuation](docs/CROSS_WORLD_CONTINUATION.md). v1.0 is the frozen reference; the v2 release candidate passed the complete qualification matrix.

U3 adds competing exact, relational and compositional models over shared experiences. Run `python -m sentinel.universal.phase3 --seeds 4`; see [U3 protocol and limitations](docs/CROSS_WORLD_U3.md).

U4 adds randomized action-effect confirmation and inherited finite-state representation routing with held-out promotion. Run `python -m sentinel.universal.phase4 --seeds 4`; see [U4 protocol and limitations](docs/CROSS_WORLD_U4.md).

U5 uses the same integrated cognitive agent for individual foraging, learned signaling and demographic resource ecology. Run `python -m sentinel.universal.phase5 --seeds 4 --steps 300`; see [U5 protocol and limitations](docs/CROSS_WORLD_U5.md).

U6 adds active-state checkpoints for integrated agents, registered structured sessions and ecological populations, plus planner expansion accounting. Run `python -m sentinel.universal.phase6 --seeds 4`; see [U6 protocol and limitations](docs/CROSS_WORLD_U6.md).

U7 adds mixed-interface lifetimes, new task families and a cross-world evidence auditor. Run `python -m sentinel.universal.phase7 --seeds 4`. See [measured U1–U5 results](docs/CROSS_WORLD_RESULTS.md) and [U7 scope](docs/CROSS_WORLD_U7.md). The published v1.0.0 reference is unchanged. See [final qualification](docs/CROSS_WORLD_QUALIFICATION.json), [U6/U7 results](docs/CROSS_WORLD_FINAL_RESULTS.md), and [v2 scope](docs/RELEASE_SCOPE_V2.md). Public v2 publication requires explicit owner approval, merge and successful main-branch CI.
