from dataclasses import asdict, replace
import json
import numpy as np
import pytest
from living_car.cloud_dna import ACTIONS, CloudGenome, ControlPolicy, content_id
from living_car.empirical_learning import AcceptanceRule, IndividualLearner, select_policy
from living_car.experience import Experience, ExperienceRepository
from living_car.egregor import Egregor, KnowledgePatch, validate_patch
from living_car.physics_backend import Condition, MuJoCoAssays, Trial
from living_car.population import Vehicle
from living_car.population_experiment import PopulationConfig, TRAIN_SPEEDS, VALIDATION_SPEEDS, TEST_SPEEDS, run_population_experiment

class TestOnlyBackend:
    """Deterministic test fixture. Never used to generate published research results."""
    __test__ = False
    def __init__(self):
        self.trials = {}
        self.requests = 0
    def evaluate(self, genome, action, condition):
        self.requests += 1
        key = content_id([genome.hardware_id, action, condition.id])
        if key not in self.trials:
            m = {"mean_residual_damage": .05 + .08 * action, "peak_contact_force_n": 10000 * (1 + (.9-action)*.02),
                 "peak_passenger_acceleration_g": 1 + (.9-action)*.01, "rms_passenger_acceleration_g": .4,
                 "max_protected_intrusion_m": 0., "total_energy_cost_j": 100 + 50*action, "repair_material_used_g": 0.}
            self.trials[key] = Trial(key, genome.hardware_id, action, asdict(condition), m,
                                     {"qpos": [0.], "damage": [0.]}, {"qpos": [action], "damage": [m["mean_residual_damage"]]}, "synthetic-unit-test-only")
        return self.trials[key]

def make_event(vehicle="car-1", context="high_speed", action=.6, phase="training"):
    genome = CloudGenome()
    condition = Condition(1.1 if context == "high_speed" else .8)
    backend = TestOnlyBackend()
    a, b = backend.evaluate(genome,.9,condition), backend.evaluate(genome,action,condition)
    return Experience(vehicle_id=vehicle, genotype_id=genome.id, hardware_id=genome.hardware_id, cohort="collective",
                      seed=7, round=1, condition_id=condition.id, context=context, action=action,
                      trial_id=b.id, reference_trial_id=a.id, metrics=b.metrics, reference_metrics=a.metrics,
                      before=b.before, after=b.after, phase=phase, condition=asdict(condition))

def test_genotype_schema_roundtrip_actual_phenotype_and_lineage():
    founder = CloudGenome()
    restored = CloudGenome.from_dict(json.loads(json.dumps(asdict(founder))))
    assert founder == restored and founder.id == restored.id
    child = founder.mutate_structure(4)
    assert child.parents == (founder.id,) and child.generation == 2 and child.mutation_history
    assert child.describe_phenotype()["degrees_of_freedom"] != founder.describe_phenotype()["degrees_of_freedom"]
    assert child.hardware_id != founder.hardware_id
    assert child.describe_phenotype()["mass_kg"] == pytest.approx(founder.describe_phenotype()["mass_kg"])

def test_validated_digital_inheritance_does_not_rebuild_a_vehicle():
    g, policy = CloudGenome(), ControlPolicy((.9,.6))
    validation = {"accepted": True, "policy_id": policy.id, "hardware_id": g.hardware_id, "id": "proof"}
    child = g.inherited_child(policy, validation)
    assert child.physical == g.physical and child.parents == (g.id,)
    assert child.inherited_policy != g.inherited_policy and child.hardware_id == g.hardware_id
    with pytest.raises(ValueError):
        g.inherited_child(policy, {**validation, "policy_id": "wrong"})
    v = Vehicle("car-1",g)
    patch = KnowledgePatch(g.hardware_id,policy,("donor",),("event",),1)
    v.apply(patch,validation)
    assert v.genome == g and v.learner.shared == policy
    with pytest.raises(ValueError,match="manufacturing"):
        v.apply(replace(patch,kind="structural_mutation"),validation)
    with pytest.raises(ValueError,match="Incompatible"):
        Vehicle("other",g.mutate_structure(4)).apply(patch,validation)
    with pytest.raises(ValueError,match="validation"):
        Vehicle("third",g).apply(patch,{**validation,"accepted":False})

def test_learning_uses_observations_and_excludes_test_data():
    learner = IndividualLearner(ControlPolicy())
    assert learner.policy(AcceptanceRule()).gains == (.9,.9)
    learner.observe(make_event())
    assert learner.policy(AcceptanceRule()).gains == (.9,.6)
    with pytest.raises(ValueError):
        learner.observe(make_event(phase="test"))
    with pytest.raises(ValueError):
        select_policy([make_event(phase="validation")], AcceptanceRule())

def test_collective_requires_more_than_one_vehicle_and_validation_rejects_harm():
    g = CloudGenome()
    egregor = Egregor(AcceptanceRule())
    egregor.share([make_event()])
    assert egregor.propose(g,ControlPolicy(),1) == []
    egregor.share([make_event("car-2")])
    patch, evidence = egregor.propose(g,ControlPolicy(),2)[0]
    assert len(patch.donors) == 2 and evidence["source_event_count"] == 2
    conditions = (Condition(.85),Condition(1.05),Condition(1.25))
    validation = validate_patch(patch,g,TestOnlyBackend(),conditions,AcceptanceRule())
    assert validation["accepted"]
    class HarmfulBackend(TestOnlyBackend):
        def evaluate(self,genome,action,condition):
            r = super().evaluate(genome,action,condition)
            if action == .6:
                r.metrics = {**r.metrics,"peak_contact_force_n":20000.}
            return r
    assert not validate_patch(patch,g,HarmfulBackend(),conditions,AcceptanceRule())["accepted"]

def test_repository_roundtrip_and_no_private_owner_fields(tmp_path):
    file = tmp_path / "population.sqlite"
    event = make_event()
    with ExperienceRepository(file) as repo:
        repo.save_genome(CloudGenome())
        repo.save_event("run",event)
        repo.save_event("run",make_event("test-car",phase="test"))
    with ExperienceRepository(file) as repo:
        restored = repo.training_events("run")
        assert restored == [event]
        payload = repo.connection.execute("SELECT payload FROM population_events WHERE vehicle_id=?",(event.vehicle_id,)).fetchone()[0]
        assert "owner" not in payload and "height_m" not in payload
        repo.save_event("second-run",event)
        assert repo.training_events("run") == [event]
        assert repo.training_events("second-run") == [event]

def test_population_reproducible_paired_conditions_equal_budget_and_real_transfer():
    config = PopulationConfig(rounds=3,seeds=(7,),bootstrap_samples=100)
    a = run_population_experiment(config,backend=TestOnlyBackend())
    b = run_population_experiment(config,backend=TestOnlyBackend())
    assert a == b
    isolated, collective = (a["replicates"][0]["cohorts"][name] for name in ("isolated","collective"))
    assert len(isolated["vehicles"]) == len(collective["vehicles"]) == 20
    assert isolated["training_event_count"] == collective["training_event_count"] == 60
    assert isolated["training_trial_requests"] == collective["training_trial_requests"] == 120
    events = a["events"]
    iso = [e for e in events if e["cohort"] == "isolated"]
    pool = [e for e in events if e["cohort"] == "collective"]
    assert [e["condition"] for e in iso] == [e["condition"] for e in pool]
    assert len({e["genotype_id"] for e in events}) == 1
    assert len({e["vehicle_id"] for e in events}) == 40
    assert a["accepted_recommendations"] > 0 and a["transfer_applications"] >= 20
    assert all(not v["transfers"] for v in isolated["vehicles"])
    assert a["paired_changes_collective_minus_isolated"]["mean_residual_damage"]["ci95"] is None

def test_split_separation_and_invalid_inputs():
    assert not set(TRAIN_SPEEDS) & set(VALIDATION_SPEEDS)
    assert not set(TRAIN_SPEEDS) & set(TEST_SPEEDS)
    assert not set(VALIDATION_SPEEDS) & set(TEST_SPEEDS)
    for value in [(-.1,.9),(float("nan"),.9),(1.1,.9)]:
        with pytest.raises(ValueError):
            ControlPolicy(value)
    with pytest.raises(ValueError):
        PopulationConfig(population_size=19)
    with pytest.raises(ValueError):
        PopulationConfig(seeds=(1,1))
    with pytest.raises(ValueError):
        Condition(10)

def test_real_mujoco_adapter_changes_action_and_preserves_trace():
    backend = MuJoCoAssays()
    genome = CloudGenome()
    a = backend.evaluate(genome,.9,Condition(1.))
    b = backend.evaluate(genome,.6,Condition(1.))
    assert a.metrics["mean_residual_damage"] != b.metrics["mean_residual_damage"]
    assert a.before["qpos"] == b.before["qpos"]
    assert a.after["qpos"] != b.after["qpos"]
    assert backend.evaluate(genome,.9,Condition(1.)) is a
    assert len(backend.trials) == 2 and backend.requests == 3
