# Cloud DNA — Phase 1 results

Experiment `4ab84340858432ca9ad3`.

Concept: Evgenii Bogomazov-Pusser · Living Things / Cloud DNA.

20 vehicles per cohort; 6 training rounds; independent training seeds (11, 29, 47).
Equal founder hardware and paired environmental sequences. Each cohort acquires the same number of training observations.

| Separate measure | Isolated | Collective | Collective − isolated | Paired 95% bootstrap interval |
|---|---:|---:|---:|---|
| Residual damage proxy | 0.0996186 | 0.0913748 | -0.00824382 | [-0.00879813, -0.00730369] |
| Peak contact force · N | 20336.9 | 20590.9 | +253.99 | [231.449, 286.059] |
| Peak cabin acceleration · g | 1.20954 | 1.21281 | +0.00326881 | [0.00170223, 0.00469229] |
| RMS cabin acceleration · g | 0.288713 | 0.288837 | +0.000123801 | [0.00010968, 0.000132119] |
| Protected-volume encroachment · m | 0 | 0 | +0 | [0, 0] |
| Adaptation + repair energy · J | 225.151 | 202.269 | -22.8819 | [-24.4926, -20.3034] |
| Damage learning-curve mean area | 0.101405 | 0.0955132 | -0.00589133 | [-0.00734191, -0.00462888] |
| Test protection-envelope violations | 0 | 0 | +0 | [0, 0] |

Accepted recommendations: **6**. Rejected: **0**. Digital transfer applications: **120**.

## Interpretation

This is an exploratory finite-model comparison, not proof of general collective intelligence, biological evolution or automotive safety.
Damage is the declared preference after applying protection and energy constraints. A lower damage proxy can accompany a higher contact peak; the table preserves that trade-off.
The acceptance rule permits at most 5% greater peak force, 0.05 g greater peak acceleration, 5% plus 1 J greater energy, and 1 mm intrusion. These are model-study margins, not certified safety limits.
The protocol was designed after an exploratory action scan at training speeds 0.7, 1.0 and 1.3 m/s. Final-test speeds were not used to choose patches.
Bootstrap intervals resample paired seed-level cohort means. Vehicles and cached identical physical conditions are not treated as independent crashes. With three seeds, intervals are exploratory and do not establish real-world generalization.
The collective arm also receives controlled validation. This is a bundled sharing-plus-validation comparison, not a causal isolation of sharing alone under matched total compute.

## Compute and exposure budget

Unique exact MuJoCo assays: 42. Total requested trials including repeated deterministic conditions: 5316.

- Seed 11: training acquisitions 120 vs 120; paired physical requests 240 vs 240; collective validation overhead 12 requests.
- Seed 29: training acquisitions 120 vs 120; paired physical requests 240 vs 240; collective validation overhead 12 requests.
- Seed 47: training acquisitions 120 vs 120; paired physical requests 240 vs 240; collective validation overhead 12 requests.

## Accepted and rejected knowledge

- Seed 11, round 3, ACCEPTED: policy (0.6, 0.9); sources 2 vehicles; recipients 20. Controlled damage reduction within declared non-inferiority margins.
- Seed 11, round 4, ACCEPTED: policy (0.6, 0.6); sources 4 vehicles; recipients 20. Controlled damage reduction within declared non-inferiority margins.
- Seed 29, round 1, ACCEPTED: policy (0.6, 0.9); sources 4 vehicles; recipients 20. Controlled damage reduction within declared non-inferiority margins.
- Seed 29, round 2, ACCEPTED: policy (0.6, 0.6); sources 2 vehicles; recipients 20. Controlled damage reduction within declared non-inferiority margins.
- Seed 47, round 2, ACCEPTED: policy (0.9, 0.6); sources 2 vehicles; recipients 20. Controlled damage reduction within declared non-inferiority margins.
- Seed 47, round 4, ACCEPTED: policy (0.6, 0.6); sources 2 vehicles; recipients 20. Controlled damage reduction within declared non-inferiority margins.

## Phase boundaries

Completed: population experiment A/B, individual memory, collective hypotheses, controlled digital transfer, versioned genotype/phenotype provenance and static Evolution Lab.
Not claimed complete: multigeneration experiments C/D, recombination/NSGA-II evolution engine, neural PyTorch controller, accelerated wear/lifetime model, Chrono/Radioss integration. Structural mutation and digital-child schemas are foundations only.

## Limitations

- Phase 1 only: a finite low-speed lateral-contact task, not the entire evolutionary programme.
- All founder bodies are identical. Transfer changes digital controller gains only; no structural rebuilding occurs.
- Learning is an empirical contextual bandit, not a PyTorch neural network or a biological evolution model.
- Every mechanical assay resets the physical specimen. Memory persists; wear does not carry across assays. This is not Lifetime Simulation.
- Exact deterministic MuJoCo outcomes are memoized for repeated conditions; this is neither a surrogate nor independent physical replication.
- Temperature, road surfaces, occupant biomechanics and real-world safety are not modeled in this first task.
- Acceptance margins are experimental decision rules, not certified safety limits. All trade-offs are reported.
- Validation is reused for transfer decisions; final test conditions are queried only after training ends and never feed learning.
- Uncertainty is estimated across training seeds, not by treating identical deterministic assays as independent crashes.
- Collective validation uses additional computation, reported separately from the equal training-acquisition budget.
- The cohort contrast combines sharing and collective validation; it does not isolate a pure sharing effect under an equal total compute budget.
