# What the tests establish

The test suite replays 57 fictional histories spanning 277 actions generated
with a reference implementation. From the repository root, run

```bash
cd task-crafter
python3.12 -m unittest discover -s tests -p test_conformance.py -v
```

This runs one test per history plus an inventory check. Each history starts
in an empty temporary directory. The Git cases use a temporary index and
disable global and system configuration. No task code from these fixtures
is executed. The two-bank demonstration is a separate example.

[The fixtures](../tests/cases.json) share a file table. Each setup lists
indices into that table in creation order. Stored state lives under
`.state/` in each workspace. The [test driver](../tests/test_conformance.py)
applies actions in order and compares the observed outcome with the reference.

| Operations | Comparisons |
|---|---|
| Freeze and digest | Files, link targets, executable flags, hashing order, SHA-256, version rows and absence of partial snapshots |
| Plans, configuration and reviews | Refusal reasons in order, folder contents, review fields, duplicate evidence and deciding rows |
| Trial, readiness and release | Permission, exit status, versions, states, missing checks, notes, errors, violations and trial counts by agent |

Messages can use different wording. Tests compare ordered rule identifiers
and the causes of blocked gates. Trial counts include only rewarded runs.
A run reaches every baseline only if it is valid and reaches all levels on
that same run. Review forms can differ in formatting. The test computes
their expected hash directly from the completed form. Refused record writes
leave the record unchanged.

The package version and the record's rules version serve different purposes.
New snapshots use the verdict rules of 1.41.0. New approvals include test
cases and each freeze records the rules version. When reading older histories
the tool honors records predating the case requirement (October 24, 2026)
and the version metadata requirement (November 5, 2026). The recorder clock
in the tests is fixed so the future-time refusal remains reproducible.

The fixtures supply static check outcomes for freeze tests. The CLI checks
the local layout and metadata. Neither the tests nor the offline gates
establish that an agent ran, a reviewer acted independently or a container
enforced isolation. Validate those facts in the intended runtime and keep
the evidence with the review.
