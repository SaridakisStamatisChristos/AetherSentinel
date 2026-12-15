# Phase VI — persistence, environmental change and qualification ledger

Predecessor 1e5d44ffaa5f217269dc7d5ad56b5f744d35422e passed push 49491520418 and PR 49491525773.

## Adaptive transition memory

The adaptive individual replaces cumulative counts with an eight-observation FIFO window per state/action. All other policy parameters are unchanged. At tick 800 the world reverses every action direction without notifying the policy. Evaluate 1200 further interactions, separately reporting early and late adaptation, and compare the cumulative model and action-independent null world. No random-start training. Per-pair windows are bounded in this finite environment, but old unvisited pairs do not expire until sampled again. The null control is stochastic; no superiority gate against the cumulative agent is asserted. The regression gate is recovery of nontrivial reward rate.

## Persistence

A versioned JSON snapshot contains world configuration, tick, position, RNG state, individual parameters, RNG state, episodic memory and transition windows. Rebuild derived counts by replaying recorded windows. Canonical encoding, SHA-256 integrity check, bounds and round-trip validation reject corruption and malformed state. Atomic file replacement avoids partial target files under ordinary process interruption; no claim of power-loss durability or authenticity against malicious edits. SHA-256 is not a signature. The snapshot contains private simulator state for replay, not accessible as input to the policy. Support is restricted to the adaptive individual and changing chain world, integer seeds within signed 64-bit range, on compatible Python random-state implementations.

## J qualification

Run 12 ordinary seeds and a disjoint 12-seed prospective replication range starting at 10000. Both conditions and both adaptive/cumulative arms are reported, including negative outcomes. CI stores raw metrics and checksums; this is internal replication, not independent external scientific review. See qualification.json for the scoped evidence ledger. A through I are experimental baselines; broader generality, unified integration of representation, causal hypotheses and structural evolution, and independently reviewed science remain open.
