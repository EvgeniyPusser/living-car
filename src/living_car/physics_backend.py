"""Small backend contract; Phase 1 uses exact existing MuJoCo assays, not a surrogate."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
from typing import Protocol
from .cloud_dna import ACTIONS, CloudGenome, content_id
from .schema import Experiment
from .simulation import simulate, MODEL_VERSION

@dataclass(frozen=True)
class Condition:
    speed_mps: float
    scenario: str = "side_contact"
    duration_s: float = 2.

    def __post_init__(self):
        if self.scenario != "side_contact" or not .6 <= self.speed_mps <= 1.5 or self.duration_s < 1.8:
            raise ValueError("Phase 1 supports a complete low-speed lateral-contact assay only.")

    @property
    def context(self):
        return "low_speed" if self.speed_mps < 1 else "high_speed"

    @property
    def id(self):
        return content_id(asdict(self))

@dataclass
class Trial:
    id: str
    hardware_id: str
    action: float
    condition: dict
    metrics: dict
    before: dict
    after: dict
    model_version: str

class PhysicsBackend(Protocol):
    def evaluate(self, genome: CloudGenome, action: float, condition: Condition) -> Trial: ...

class MuJoCoAssays:
    """Memoization of identical deterministic assays, never a learned outcome predictor.

    Agents receive an observation only when they request its trial. A shared computation cache
    does not give isolated agents access to other agents' experience.
    """
    def __init__(self):
        self.trials: dict[str, Trial] = {}
        self.requests = 0
        digest = hashlib.sha256()
        for name in ("schema.py", "body.py", "brain.py", "simulation.py"):
            digest.update((Path(__file__).parent / name).read_text(encoding="utf-8").encode())
        self.model_signature = MODEL_VERSION + ":" + digest.hexdigest()[:16]

    def evaluate(self, genome: CloudGenome, action: float, condition: Condition):
        if action not in ACTIONS:
            raise ValueError("Action outside the bounded task.")
        self.requests += 1
        key = content_id({"hardware": genome.hardware_id, "action": action,
                          "condition": asdict(condition), "model": self.model_signature})
        if key not in self.trials:
            # Seed controls an assay identifier; lateral-contact physics has no random forcing.
            seed = int(condition.id[:8], 16)
            run = simulate(Experiment(genome=genome.physical, control_scale=action, speed_mps=condition.speed_mps,
                                      scenario=condition.scenario, duration_s=condition.duration_s,
                                      sample_every=100, seed=seed), True)
            run.metrics.pop("ergonomic_configuration", None)
            metrics = {name: run.metrics[name] for name in (
                "mean_residual_damage", "peak_contact_force_n", "peak_passenger_acceleration_g",
                "rms_passenger_acceleration_g", "max_protected_intrusion_m", "total_energy_cost_j",
                "repair_material_used_g", "repaired_damage_sum", "max_permanent_panel_deformation_m")}
            def state(frame):
                return {name: frame[name] for name in ("time_s", "qpos", "damage", "plastic_m", "mechanical_j",
                                                       "actuation_j", "repair_j", "repair_material_used_g")}
            self.trials[key] = Trial(key, genome.hardware_id, action, asdict(condition), metrics,
                                     state(run.frames[0]), state(run.frames[-1]), MODEL_VERSION)
        return self.trials[key]
