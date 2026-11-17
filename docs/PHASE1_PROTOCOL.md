# Phase 1 — controlled individual and collective learning

## Fixed scope

Two cohorts of 20 identical founder vehicles are compared across independent training seeds 11, 29 and 47. Each vehicle acquires six individual observations. The cohort names are `isolated` and `collective`. The genotype, initial mechanical state and paired operating-condition schedule are equal. Learned actions may differ after experience is acquired.

An assay is a reset, two-second low-speed lateral-contact event in the existing MuJoCo body model. Individuals retain **memory**, policy history and operational records; physical plasticity and wear are reset between assays. This distinction is deliberate: this experiment does not model a continuous lifetime or turn six collisions into a claimed number of real years.

## Actual learning task

The bounded action is a retraction gain in `{0, 0.3, 0.6, 0.9}`. Observation context has two speed bands: below 1 m/s and at least 1 m/s. The policy stores one action per band. A counted empirical contextual bandit learns from actual candidate/reference assay pairs. It selects the lowest observed damage change after protection and energy constraints, with energy as a tie-breaker. This is a stated constrained preference, not a hidden weighted fitness or a trained neural network.

The existing physical safety layer still caps target travel to 80% of elastic yield, actuator force and positive-work allocation; depleted energy invokes passive fallback. Gains cannot exceed the inherited action envelope. A policy update cannot modify the body, topology, material identity or protected-cell geometry.

## Experimental partitions

| Role | Speeds (m/s) | Allowed use |
|---|---|---|
| Training | 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3 | Individual acquisition and pooled recommendations |
| Validation | 0.85, 1.05, 1.25 | Controlled candidate-versus-reference gates |
| Final test | 0.75, 0.95, 1.15, 1.35 | Post-training analysis only |

Every vehicle's environment and exploration generator use independent streams derived from root seed and individual index. Corresponding individuals in the two cohorts receive the same condition schedules and exploration random streams. Physical lateral contact is deterministic at fixed inputs: a new arbitrary seed is not falsely counted as a new stochastic crash realization.

The protocol was designed after a pilot scan at training speeds 0.7, 1.0 and 1.3 m/s. Final-test conditions are not consulted to propose or approve an update. Saved historical policies are evaluated **after both cohorts finish training** to construct learning curves. A researcher can inspect test curves, but the learning algorithms cannot ingest them.

## Egregor

Egregor pools only collective training records with compatible hardware identities. Observations contain a candidate and a reference outcome under the **same** physical condition, reducing the error of comparing damage from different load severities. At least two different source individuals are needed for a recommendation. This remains observational evidence; it generates a hypothesis rather than proving general benefit.

Each proposed context-local policy edit is then re-simulated on the validation partition. A gate requires mean damage reduction and no violation of the declared limits: at most 5% higher contact peak, 0.05 g higher peak cabin acceleration, 5% plus 1 J more energy, and no more than 1 mm protected-volume encroachment. These study margins are not regulatory or biological safety criteria. A decrease in damage can be accompanied by increased force; all criteria remain in the report.

Rejected updates remain recorded. An accepted digital policy is installed only on compatible recipients, with source event IDs, donors, validation cases, before/after policy identity and recipient IDs retained. Structural changes are rejected as in-lifetime digital uploads. `CloudGenome.inherited_child()` likewise requires a matching validation record before acquired control can appear in an offspring specification.

## Budget and causal interpretation

Both cohorts acquire the same number of training observations and paired physical trial requests. Collective validation costs additional trial requests and is reported separately. The comparison therefore measures a **sharing-plus-validation intervention**; it does not isolate a pure sharing effect at equal total compute. A later budget-matched ablation is necessary for that claim.

Exact repeated MuJoCo conditions are memoized. The cache is an implementation optimization, not a learned physics approximation. Isolated agents cannot read cached outcomes without their own declared acquisition. Each recorded outcome identifies the hardware, condition, action, numerical model and source signature. SQLite and JSON preserve provenance.

## Analysis

Report damage, peak force, peak and RMS cabin acceleration, protected-volume encroachment, adaptation/repair energy and repair resource consumption separately. RMS acceleration is integrated over the actual solver steps. Protection-envelope violations are counted as study-constraint violations, not real-world functional failures or occupant injuries.

Use paired cohort means for each independent training seed. Bootstrap these **seed-level** differences; do not treat 20 vehicles sharing deterministic benchmark conditions as 20 independent crashes. With three seeds, intervals are exploratory. Learning speed is summarized by the area under the post-hoc held-out damage curve across acquisition rounds. The displayed Pareto frontier uses six separate objectives, with a two-dimensional projection explicitly labeled.

## Run and inspect

```powershell
.\.venv312\Scripts\python.exe -m living_car population
.\.venv312\Scripts\python.exe -m pytest -q
```

Outputs: `results/population/experiment.json`, `events.jsonl`, `vehicles.csv`, `comparison.png`, `RESULTS.md`; persistent data: `data/population.sqlite`. `assets/population-data.js` supplies the root-level `evolution.html` viewer without adding a web backend. Opening the existing car simulation remains unchanged.

## Explicit next phases

Population genetic reproduction, recombination/NSGA-II, experiments C/D, calibrated degradation/lifetimes, PyTorch neural learning and alternative physics backends are not claimed complete. Genotype mutation and validated-child helpers provide tested foundations only. No result is presented as evidence of biological evolution, consciousness, real automotive safety or general collective intelligence.
