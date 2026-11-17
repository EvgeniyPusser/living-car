# Related research simulators and adoption decisions

Research reviewed 17 November 2026. This is an implementation/design review, not a claim of numerical equivalence. No third-party simulator source was copied into Living Car and none of these systems is a new mandatory dependency.

## EvoGym

[Official repository](https://github.com/EvolutionGym/evogym), [GA implementation](https://github.com/EvolutionGym/evogym/blob/main/examples/ga/run.py), [MIT license](https://github.com/EvolutionGym/evogym/blob/main/LICENSE).

EvoGym represents soft robots through voxel types and their connections. Its examples search over body structures while learning control policies; the GA saves body/connection and controller artifacts separately, tracks distinct structures and supports resumable experiments. Morphology and policy performance must be evaluated together.

Adopted as design patterns: separate generative body genes from acquired control, deterministic identity for configurations, per-individual evaluation records and reproducible population checkpoints. Living Car's physical genes generate actual MuJoCo joints/panels instead of voxels. This Phase 1 task holds morphology fixed to isolate digital learning. Future body/controller co-design must re-evaluate a learned policy after structural mutation rather than assuming transfer.

MIT permits reuse subject to notices; no code is reused here. EvoGym's soft-body locomotion model and rewards are not crash or automotive damage models. Its GA/PPO examples do not establish Cloud DNA's hypothesis of cumulative validated knowledge sharing.

## RoboGen / EPFL

[EPFL overview](https://www.epfl.ch/labs/lis/research/evolutionary-robotics/), [source repository and license](https://github.com/lis-epfl/robogen), [RobotRepresentation.h reviewed through GitHub](https://github.com/lis-epfl/robogen/blob/master/src/evolution/representation/RobotRepresentation.h).

RoboGen co-evolves modular robot bodies and neural controllers. Its source distinguishes a lightweight evolutionary robot representation from the simulated robot; body-part and neural-network representations are owned and copied together, and serialization supports communication/checkpoints. This demonstrates why genotype-to-phenotype construction and controller identity must be explicit.

Adopted as architecture, through original Python code: `CloudGenome` owns physical architecture and an inherited policy; `instantiate()` generates a real body; manufacturing mutations create a child architecture, while digital policies can update an existing compatible individual only after validation. Ancestry is recorded independently of individual operational memory.

The repository declares GPL-3.0-or-later. No GPL source is copied or linked. Future direct integration requires a separate licensing/build review. RoboGen's printable modular bodies, fabrication constraints and tasks differ from a damaged automobile and do not validate regeneration or lifelong material transformation.

## Project Chrono / PyChrono

[Official project](https://projectchrono.org/), [Python API](https://api.projectchrono.org/pychrono_introduction.html), [vehicle examples](https://github.com/projectchrono/chrono/tree/main/src/demos/python/vehicle), [BSD-style license](https://github.com/projectchrono/chrono/blob/main/LICENSE).

Chrono supplies multibody mechanics, vehicle subsystems and finite-element/multiphysics capabilities. PyChrono exposes much, but not all, of its C++ API. It is relevant for suspension, tires, flexible components and independently reproduced mechanical events.

Decision: retain MuJoCo. `PhysicsBackend.evaluate()` separates conditions, phenotype, bounded action and recorded physical outcomes. A future Chrono backend must construct equivalent masses, connections, material assumptions and boundary conditions, then compare impulse, energy, displacement and damage definitions. Returning similarly named fields is not sufficient numerical validation.

No adapter is claimed implemented, and no Chrono package is installed by this change. BSD-style terms allow integration with retained notices; optional modules and dependencies still require their own review. Chrono's flexible structures would require a new calibrated model, not an automatic upgrade of the current rigid-panel proxy.

## NVIDIA Isaac Lab

[Official repository](https://github.com/isaac-sim/IsaacLab), [reproducibility guidance](https://isaac-sim.github.io/IsaacLab/main/source/how-to/reproducibility.html), [license](https://github.com/isaac-sim/IsaacLab/blob/main/LICENSE).

Isaac Lab organizes learning environments, observations/actions, physics backends, resets and parallel robot training. Its reproducibility guidance treats seed and numerical/backend settings as part of the experiment rather than assuming that seeded training alone guarantees reproducibility.

Adopted patterns: independent `SeedSequence` streams per virtual vehicle, separately declared training/validation/test conditions, saved policy snapshots, backend version/source fingerprints and distinct physical-state resets versus persistent learning memory. Phase 1 uses CPU MuJoCo with memoized identical deterministic assays, not GPU simulation or a claim of large-scale parallelism.

Isaac Lab's own code is BSD-3-Clause; Isaac Sim, assets and other components have additional terms. No dependency or source is imported. PyTorch training is deferred to the explicit neural-learning phase. The empirical bandit implemented here is not a disguised PPO/Isaac controller.

## CARLA

[Official repository and MIT code license](https://github.com/carla-simulator/carla), [sensor lifecycle and data](https://carla.readthedocs.io/en/latest/core_sensors/).

CARLA provides road environments, actors, sensors and scenario variability for autonomous-driving research. Sensor data is associated with simulated actors and capture conditions; reproducible observations need scenario/state provenance.

Adopted pattern: conditions and before/after records are explicit in every individual experience, with a physical trial identifier. A future CARLA environment could produce operating scenarios, but would not replace the structural/contact backend. No traffic, road-surface, camera, lidar or weather capability is claimed in Phase 1: its environment variation is lateral approach speed only.

The code's MIT license does not automatically establish rights to every engine or asset dependency. No CARLA code/assets are bundled. Its vehicle/driving interface is not a calibrated deformable crash solver.

## Altair Radioss

[Official solver features](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/features_intro_rad_c.htm), [user guide](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/rad_user_guide_intro_c.htm).

Radioss documents explicit nonlinear structural analysis, material/element formulations and crash/impact workflows. It is relevant as an independent, higher-fidelity validation path for selected designs and energy/force histories. It is not needed for online population selection.

Decision: keep optional offline validation outside the Phase 1 dependency graph. Comparing results would require calibrated material laws, meshes, consistent contacts, boundary conditions and independent damage/injury definitions. The current rigid-panel plastic-link proxy cannot be presented as an equivalent Radioss crash model.

The feature documentation is not a source-code reuse license. No commercial solver code or entitlement is obtained or assumed. OpenRadioss is a separate distribution whose exact version, availability and license would need an independent audit before reuse; commercial and open-source names must not be conflated.

## What was actually implemented

Original Python implementations now separate generative architecture, phenotype identity, individual online learning, controlled collective recommendations, compatible digital transfer, SQLite provenance and paired cohort experiments. The associated Evolution Lab reads actual exported results.

Not implemented in Phase 1: neural controller training, full body/controller co-evolution, NSGA-II reproduction, CARLA operating environments, a Chrono backend, Radioss validation or accelerated technological lifetimes. The existing Pareto helper retains separate objectives for displaying the finite population; it is not described as a complete genetic optimizer.

"Learning" here means updating a contextual finite-action policy from measured paired physical experience. "Inheritance" means versioned transmission of validated policy information, with explicit compatibility and physical feasibility checks. "Evolution" of multiple generations remains an experiment to be implemented and tested, not a synonym for this first learning comparison.
