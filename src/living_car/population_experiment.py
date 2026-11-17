"""Phase 1: paired cohorts of 20+ independent learners, with audited collective transfer."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import hashlib
import platform
import sys
import mujoco
import numpy as np
from .cloud_dna import CloudGenome, ControlPolicy, content_id
from .empirical_learning import AcceptanceRule
from .egregor import Egregor, validate_patch
from .experience import Experience, ExperienceRepository
from .physics_backend import Condition, MuJoCoAssays
from .population import Vehicle
from .pareto import OBJECTIVES, nondominated_indices

TRAIN_SPEEDS = (.7, .8, .9, 1., 1.1, 1.2, 1.3)
VALIDATION_SPEEDS = (.85, 1.05, 1.25)
TEST_SPEEDS = (.75, .95, 1.15, 1.35)

@dataclass(frozen=True)
class PopulationConfig:
    population_size: int = 20
    rounds: int = 6
    seeds: tuple[int, ...] = (11, 29, 47)
    rule: AcceptanceRule = field(default_factory=AcceptanceRule)
    bootstrap_samples: int = 4000

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if not 20 <= self.population_size <= 1000 or not 1 <= self.rounds <= 100:
            raise ValueError("Use 20–1000 vehicles per cohort and 1–100 training rounds.")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(not isinstance(s, int) or s < 0 for s in self.seeds):
            raise ValueError("Independent root seeds must be unique nonnegative integers.")
        if not 100 <= self.bootstrap_samples <= 100000:
            raise ValueError("Use 100–100000 bootstrap draws.")

def source_fingerprint():
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_text(encoding="utf-8").encode())
    return digest.hexdigest()

def _evaluate_policy(backend, genome, policy):
    cases = []
    for speed in TEST_SPEEDS:
        condition = Condition(speed)
        trial = backend.evaluate(genome, policy.action(condition.context), condition)
        cases.append({"condition": asdict(condition), "condition_id": condition.id, "trial_id": trial.id, "metrics": trial.metrics})
    metrics = {key: float(np.mean([case["metrics"][key] for case in cases])) for key in OBJECTIVES}
    metrics["repair_material_used_g"] = float(np.mean([c["metrics"]["repair_material_used_g"] for c in cases]))
    return metrics, cases

def _bootstrap(values, seed, draws):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return {"mean": float(values[0]), "ci95": None, "independent_seed_count": 1,
                "note": "One root seed cannot estimate between-run uncertainty."}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(x) for x in np.quantile(means, [.025, .975])],
            "independent_seed_count": len(values), "note": "Paired bootstrap over root-seed cohort means; exploratory with few seeds."}

def run_population_experiment(config: PopulationConfig, repository: ExperienceRepository | None = None,
                              backend=None, progress=None):
    backend = backend or MuJoCoAssays()
    genome = CloudGenome()
    experiment_id = content_id({"config": asdict(config), "source": source_fingerprint()})
    report = {"schema_version": 1, "phase": "1 — controlled collective learning", "experiment_id": experiment_id,
              "config": asdict(config), "founder_genotype": asdict(genome), "founder_id": genome.id,
              "source_sha256": source_fingerprint(),
              "software": {"python": sys.version.split()[0], "numpy": np.__version__, "mujoco": mujoco.__version__, "platform": platform.system()},
              "splits": {"training_speeds_mps": TRAIN_SPEEDS, "validation_speeds_mps": VALIDATION_SPEEDS, "test_speeds_mps": TEST_SPEEDS},
              "replicates": [], "events": [], "limitations": [
                  "Phase 1 only: a finite low-speed lateral-contact task, not the entire evolutionary programme.",
                  "All founder bodies are identical. Transfer changes digital controller gains only; no structural rebuilding occurs.",
                  "Learning is an empirical contextual bandit, not a PyTorch neural network or a biological evolution model.",
                  "Every mechanical assay resets the physical specimen. Memory persists; wear does not carry across assays. This is not Lifetime Simulation.",
                  "Exact deterministic MuJoCo outcomes are memoized for repeated conditions; this is neither a surrogate nor independent physical replication.",
                  "Temperature, road surfaces, occupant biomechanics and real-world safety are not modeled in this first task.",
                  "Acceptance margins are experimental decision rules, not certified safety limits. All trade-offs are reported.",
                  "Validation is reused for transfer decisions; final test conditions are queried only after training ends and never feed learning.",
                  "Uncertainty is estimated across training seeds, not by treating identical deterministic assays as independent crashes.",
                  "Collective validation uses additional computation, reported separately from the equal training-acquisition budget.",
                  "The cohort contrast combines sharing and collective validation; it does not isolate a pure sharing effect under an equal total compute budget.",
              ]}
    if repository:
        repository.save_genome(genome)
    validation_conditions = tuple(Condition(v) for v in VALIDATION_SPEEDS)
    for seed in config.seeds:
        plans = []
        for i in range(config.population_size):
            env_rng = np.random.default_rng(np.random.SeedSequence([seed, i, 101]))
            plans.append([Condition(float(v)) for v in env_rng.choice(TRAIN_SPEEDS, config.rounds)])
        replicate = {"seed": seed, "cohorts": {}, "recommendations": []}
        for cohort in ("isolated", "collective"):
            vehicles = [Vehicle(f"s{seed}-{cohort}-v{i:03d}", genome) for i in range(config.population_size)]
            rngs = [np.random.default_rng(np.random.SeedSequence([seed, i, 202])) for i in range(config.population_size)]
            egregor = Egregor(config.rule)
            run_id = f"{experiment_id}:{seed}:{cohort}"
            decisions = []
            start_requests = getattr(backend, "requests", 0)
            validation_requests = 0
            training_failures = 0
            for round_index in range(config.rounds):
                round_events = []
                for i, vehicle in enumerate(vehicles):
                    condition = plans[i][round_index]
                    action, explore = vehicle.learner.choose(condition.context, config.rule, rngs[i],
                                                            genome.exploration_probability, first_round=round_index == 0)
                    baseline = backend.evaluate(genome, genome.inherited_policy.action(condition.context), condition)
                    trial = backend.evaluate(genome, action, condition)
                    event = Experience(vehicle_id=vehicle.id, cohort=cohort, seed=seed, round=round_index + 1,
                                       genotype_id=genome.id, hardware_id=genome.hardware_id, condition_id=condition.id,
                                       context=condition.context, action=action, metrics=trial.metrics, reference_metrics=baseline.metrics,
                                       trial_id=trial.id, reference_trial_id=baseline.id, before=trial.before, after=trial.after,
                                       condition=asdict(condition), exploration=explore)
                    vehicle.observe(event)
                    round_events.append(event)
                    training_failures += not config.rule.protection_passes(trial.metrics, baseline.metrics)
                    report["events"].append({"id": event.id, **asdict(event)})
                    if repository:
                        repository.save_event(run_id, event)
                if cohort == "collective":
                    egregor.share(round_events)
                    current = vehicles[0].learner.shared or genome.inherited_policy
                    for patch, hypothesis in egregor.propose(genome, current, round_index + 1):
                        key = (patch.hardware_id, patch.policy.id)
                        if key in egregor.attempted:
                            continue
                        egregor.attempted.add(key)
                        before = getattr(backend, "requests", 0)
                        validation = validate_patch(patch, genome, backend, validation_conditions, config.rule)
                        validation_requests += getattr(backend, "requests", 0) - before
                        decision = {"patch_id": patch.id, "round": patch.round, "policy": asdict(patch.policy),
                                    "hardware_id": patch.hardware_id, "donors": patch.donors,
                                    "source_events": patch.source_events, "hypothesis": hypothesis,
                                    "validation": validation, "recipient_ids": []}
                        if validation["accepted"]:
                            for vehicle in vehicles:
                                vehicle.apply(patch, validation)
                                decision["recipient_ids"].append(vehicle.id)
                        decisions.append(decision)
                        if repository:
                            repository.save_decision(run_id, decision)
                        # One proposal per round: two individually valid edits are not automatically valid together.
                        break
                for vehicle in vehicles:
                    vehicle.snapshot(round_index + 1, config.rule)
                if progress:
                    progress(f"seed {seed} / {cohort} / round {round_index + 1}/{config.rounds}")
            acquisition_requests = getattr(backend, "requests", 0) - start_requests - validation_requests
            replicate["cohorts"][cohort] = {"vehicles": [v.summary() for v in vehicles],
                "training_event_count": config.population_size * config.rounds,
                "training_trial_requests": acquisition_requests, "validation_trial_requests": validation_requests,
                "training_protection_violations": int(training_failures),
                "recurring_failures": egregor.recurring_failures() if cohort == "collective" else []}
            replicate["recommendations"].extend(decisions)
        # Training for BOTH cohorts is finished before any final-test query.
        for group in replicate["cohorts"].values():
            curve = []
            for round_number in range(config.rounds + 1):
                rows = []
                for vehicle in group["vehicles"]:
                    policy = ControlPolicy(tuple(vehicle["policy_history"][round_number]["gains"]))
                    metrics, cases = _evaluate_policy(backend, genome, policy)
                    rows.append(metrics)
                    if round_number == config.rounds:
                        vehicle["test_metrics"] = metrics
                        vehicle["test_cases"] = cases
                        violations = 0
                        for case in cases:
                            condition = Condition(**case["condition"])
                            ref = backend.evaluate(genome, .9, condition)
                            violations += not config.rule.protection_passes(case["metrics"], ref.metrics)
                        vehicle["test_protection_violations"] = int(violations)
                curve.append({"round": round_number, **{key: float(np.mean([row[key] for row in rows])) for key in OBJECTIVES}})
            group["learning_curve"] = curve
            group["test_metrics"] = {key: float(np.mean([v["test_metrics"][key] for v in group["vehicles"]])) for key in OBJECTIVES}
            group["test_protection_violations"] = sum(v["test_protection_violations"] for v in group["vehicles"])
            group["damage_curve_auc"] = float(sum((a["mean_residual_damage"] + b["mean_residual_damage"]) / 2
                                                  for a, b in zip(curve, curve[1:])) / config.rounds)
        rows = [v["test_metrics"] for group in replicate["cohorts"].values() for v in group["vehicles"]]
        all_vehicles = [v for group in replicate["cohorts"].values() for v in group["vehicles"]]
        replicate["pareto_vehicle_ids"] = [all_vehicles[i]["id"] for i in nondominated_indices(rows)]
        report["replicates"].append(replicate)
    report["paired_changes_collective_minus_isolated"] = {}
    for key in (*OBJECTIVES, "damage_curve_auc", "test_protection_violations"):
        values = []
        for replicate in report["replicates"]:
            a, b = replicate["cohorts"]["isolated"], replicate["cohorts"]["collective"]
            values.append(b["test_metrics"][key] - a["test_metrics"][key] if key in OBJECTIVES else b[key] - a[key])
        report["paired_changes_collective_minus_isolated"][key] = _bootstrap(values, 101, config.bootstrap_samples)
    report["accepted_recommendations"] = sum(d["validation"]["accepted"] for r in report["replicates"] for d in r["recommendations"])
    report["rejected_recommendations"] = sum(not d["validation"]["accepted"] for r in report["replicates"] for d in r["recommendations"])
    report["transfer_applications"] = sum(len(v["transfers"]) for r in report["replicates"] for g in r["cohorts"].values() for v in g["vehicles"])
    report["compute"] = {"trial_requests": getattr(backend, "requests", 0), "unique_exact_assays": len(getattr(backend, "trials", {})),
                         "note": "Cache hits repeat exact deterministic physical conditions; they are not independent uncertainty samples."}
    report["physics_trials"] = [asdict(t) for t in getattr(backend, "trials", {}).values()]
    if repository:
        for trial in getattr(backend, "trials", {}).values():
            repository.save_trial(trial)
        repository.save_report(report)
    return report
