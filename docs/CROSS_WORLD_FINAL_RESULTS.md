# Final measured U6/U7 results

Candidate commit 3f964386e1e53c96220b88de32420233de0dc2a9. Both push run 49506532914 and PR run 49506540671 completed successfully; 177 tests passed on Python 3.13/3.14 on Linux and Windows. All 16 qualification and cross-world matrix jobs across both runs passed. Historical U1–U5 results are retained in CROSS_WORLD_RESULTS.md.

## Provenance

Downloaded two cross-world archives from PR run 49506540671:
- Ubuntu Python 3.14, artifact 16862843132, ZIP SHA-256 0cea653c914554a723cc85ea1feb70bb55034abbdb39f313d53c556080938a3f.
- Windows Python 3.14, artifact 16861689715, ZIP SHA-256 7c97dccdbb5f95a86559ae850174018de08a0ca52a525a7ed4a3d62886e64b71.

Both archive digests matched GitHub metadata; all twelve experiment file digests matched each archive's manifest. Both executable audits reported 421200 interaction rows, 28800 ecology ticks, 80 recovery cases, and zero recorded null confirmations. Counts are per suite, not additive across platform repetitions. Two parsed JSON experiment files matched exactly; U3 primary and replication summaries differed in only four floating-point fields, maximum absolute difference 1.3877787807814457e-17. All other experiment summaries agreed exactly where present. This is numerical agreement on these runs, not a byte-identical cross-platform snapshot guarantee.

## U6 and lifetime continuity

All 48 U6 active recovery cases reported exact roundtrip, continuation traces and final state. Largest observed U6 snapshot was 763493 bytes on the Linux artifact. Across eight U7 lifetimes, all tracked founders entered as the original live object, survived the engineered resource ecology, replayed exactly and resumed individual learning. Each progressed from 280 decisions before entry to 360 after ecology and 480 after the final task. These are bounded controlled lifetimes, with engineered initial reserves; survival is not assured in other conditions.

## U7 mean reward per interaction

Four primary and four disjoint replication seeds. The memory-disabled agent retains architecture routing, but does not retain prior-world experience banks. The random arm uses uniform intervention choices; all arms have access to identical public observation contracts.

| Task | Primary persistent | Primary memory-disabled | Primary random | Replication persistent | Replication memory-disabled | Replication random |
|---|---:|---:|---:|---:|---:|---:|
| Bandit | .71125 | .71125 | .50125 | .69875 | .69875 | .49687 |
| Relational | .74313 | .74313 | .49125 | .75562 | .75562 | .49188 |
| Renamed | .76100 | .75800 | .52800 | .75900 | .75800 | .51300 |
| Reversed | .68375 | .69250 | .51375 | .70188 | .70937 | .52187 |
| Directed route | .09906 | .09906 | .01656 | .09563 | .09469 | .01594 |
| Conjunction | .71550 | .71550 | .36500 | .72650 | .72400 | .37900 |
| Delayed | .29750 | .29833 | .13958 | .30875 | .30875 | .15500 |
| Sequence | .26917 | .26917 | .16000 | .26750 | .26917 | .14125 |
| Fractional | .55359 | .55359 | .33891 | .55828 | .56016 | .34266 |
| Hidden choice | .49875 | .49875 | .49458 | .47125 | .47667 | .50083 |

The persistent agent exceeds random mean reward on all nine learnable task families in both seed suites. Directed route is a reward-per-interaction measure, not an episode-success percentage. Hidden choice has an analytically unavoidable expected reward of .5 for every policy; finite sample differences are noise, not evidence of special cognition. Cross-world retention itself is not a general performance improvement: it ties or nearly ties memory-disabled behavior on many tasks, and early reversed-world reward is worse (primary .615 versus .665; replication .600 versus .685). These are descriptive results in engineered tasks without independent external replication. No claim of AGI, universal performance, or unbounded generalization.

## Release gate

All scoped U1–U7 implementation gates are qualified at the candidate. A final version/documentation/publishing commit still requires exact-head qualification, explicit owner approval, and successful main-branch CI before public release. Remaining limits are in RELEASE_SCOPE_V2.md.
