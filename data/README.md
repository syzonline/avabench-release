# AvaBench suites

The fixed task suites used in the paper. They are build artifacts: the executable resources and handlers live in [`src/envtoolbench/v2/`](../src/envtoolbench/v2/), and these files fix the seeds, the request wording and the certificates.

| Directory | Suite | Contents |
|---|---|---|
| `structural/` | L3 | 400 tasks (80 targets × 5 fixtures, 8 domains); two- and three-step chains |
| `structural_l4/` | L4 | 320 tasks (64 targets × 5 fixtures); four-step chains, each extending an L3 target by one request-named dependency |
| `semantic/` | Semantic | 350 tasks (35 same-signature action pairs, 70 actions × 5 fixtures) with read-only observers |

Every directory holds `registry.json` (seed, domains, tool signatures, resource schemas, operation chains or action pairs) and `queries.json` (request text, canonical arguments, target postcondition, task identifiers). `structural_l4/` also holds `certifications.json` (exhaustive reachability certificate for each of the 3,200 task × condition pairs), `experiment_tasks.json` (3 tasks per operation) and `pilot_tasks.json` (50 tasks balanced over domains).

`python -m environments.build_l4` rebuilds and certifies `structural_l4/` byte for byte (pass `--data <copy of data/>` to check without overwriting), and `python -m environments.validate_l3` certifies the L3 suite. `SHA256SUMS` lists every file; check with `shasum -a 256 -c SHA256SUMS` from this directory. The hashes of `queries.json` and `registry.json` also appear as `data_sha256` in every run protocol.
