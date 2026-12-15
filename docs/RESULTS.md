# Measured research baseline — Phase IX

Source commit d486d96aeb2d75ea03856c5eb38a610f050eb9fd, PR run 49496636522 (four successful jobs), push run 49496629184. Observed 101 tests passed. Python 3.13/3.14 on Linux/Windows.

## Evidence provenance

Downloaded artifacts from PR run:
- Ubuntu Python 3.14, ID 16857564981, ZIP SHA-256 ba65419b86f266064838c50a9f01fc3bd4b30d8ecb3d6ffa2d192c3efc182b1c.
- Windows Python 3.14, ID 16859070044, ZIP SHA-256 b9a5542387e5ae3949ce13817727213c7b2aab65caed9743e00aa32688c17360.

All 13 experiment file digests matched their manifests in both archives; both ZIP digests matched the GitHub metadata. Nine parsed experiment JSON files matched exactly across the two platforms. Phase III and V differences were floating-point rounding only (maximum absolute 5.56e-17 and 7.78e-15 respectively). Phase VIII primary and replication differed only in snapshot byte lengths/digests (16 and 2 differing scalar fields). The same-platform replay flags were true. Cross-platform byte-identical checkpoint serialization is not established. The archives contain all raw seed results; retain externally because Actions artifact retention is finite.

## Observations

| Experiment | Measured result |
|---|---|
| I | Structured reward advantage +0.2695, Brier improvement +0.10194; null reward advantage 0, Brier improvement -0.00179 |
| II | Temporal reward advantage +0.2892, terminal Brier improvement +0.15744; 20/20 structured and 0/20 null causal confirmations |
| III | Information gain Brier 0.11525 versus entropy 0.15998 and uniform 0.11527; misspecified information gain 0.24242 versus uniform 0.23562 |
| III abstraction | Pooled Brier 0.09096 versus raw 0.09430 |
| IV | Planning success 1.0 versus myopic 0.20 and random 0.13333; null all 0.15208 |
| IV evolution | Holdout accuracy 1.0 versus random search 0.93938, 416 evaluations per arm |
| V | Frozen signaling expected success 0.98670 versus randomized 0.5 |
| VI | Structured late reward rate adaptive 0.13722 vs cumulative 0.02028; replication 0.13542 vs 0.02361; null difference 0 in both |
| VII | Integrated success 0.90442 vs founder 0.49725 and random 0.306; replication 0.89558 vs 0.50067 and 0.30133 |
| VIII | Final adaptive success 0.89697 primary / 0.90381 replication; restarted 0.74268 / 0.68481; frozen 0.86987 / 0.70386 |
| VIII social | Intact adaptive 0.84424 / 0.76611; randomized 0.48779 / 0.49902 |
| IX | All 192 configured ecology runs reported exact replay and energy balance |

## Negative results and limitations

VII causal override contributed zero extra reward and executed zero overrides in the observed seed suites; the no-causal arm and exhaustive planner tied the integrated arm. VIII information-seeking and uniform probes tied on final individual reward in both suites; communication differed in replication, without a general superiority claim. III under model mismatch uniform probes had lower Brier error than information gain. Under IX scarcity (16 seeds), extinctions were adaptive 12, uniform 9, genome-only 13, no-mutation 12. All ordinary and null runs survived. Genome-only maintained larger final ordinary populations (12.25 / 12.125) than adaptive (7.5 / 7.875); costly probes can disadvantage reproduction. These are associations within a bounded simulated ecology, not isolated causal estimates for every mechanism. No post-hoc removal of losing conditions.

The comparisons use finite engineered tasks and internal disjoint seed replication, not external scientific replication. Reported descriptive means are not universal guarantees, novel algorithm claims or consciousness evidence.
