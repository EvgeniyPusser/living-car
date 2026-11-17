"""Versioned generative architecture and bounded, digitally transferable knowledge.

Physical genes retain the existing MuJoCo generator. A policy update never changes metal.
"""
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from .schema import Genome

CONTEXTS = ("low_speed", "high_speed")
ACTIONS = (0.0, 0.3, 0.6, 0.9)

def content_id(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()[:20]

@dataclass(frozen=True)
class ControlPolicy:
    gains: tuple[float, float] = (.9, .9)
    controller: str = "contextual-bounded-pd-v1"
    schema_version: int = 1

    def __post_init__(self):
        object.__setattr__(self, "gains", tuple(self.gains))
        if len(self.gains) != 2 or any(not math.isfinite(v) or v not in ACTIONS for v in self.gains):
            raise ValueError("Policy gains must be two members of the declared bounded action set.")
        if self.controller != "contextual-bounded-pd-v1" or self.schema_version != 1:
            raise ValueError("Unsupported policy schema/controller.")

    @property
    def id(self):
        return content_id(asdict(self))

    def action(self, context: str) -> float:
        if context not in CONTEXTS:
            raise ValueError("Unknown observation context.")
        return self.gains[CONTEXTS.index(context)]

@dataclass(frozen=True)
class CloudGenome:
    physical: Genome = field(default_factory=Genome)
    inherited_policy: ControlPolicy = field(default_factory=ControlPolicy)
    parents: tuple[str, ...] = ()
    generation: int = 1
    mutation_history: tuple[str, ...] = ()
    schema_version: int = 2
    learning_algorithm: str = "empirical-contextual-bandit-v1"
    exploration_probability: float = .3

    def __post_init__(self):
        object.__setattr__(self, "parents", tuple(self.parents))
        object.__setattr__(self, "mutation_history", tuple(self.mutation_history))
        if self.schema_version != 2 or self.generation < 1 or not 0 <= self.exploration_probability <= 1:
            raise ValueError("Invalid Cloud DNA schema, generation or learning parameter.")
        if self.learning_algorithm != "empirical-contextual-bandit-v1":
            raise ValueError("Unsupported learning algorithm.")

    @property
    def id(self):
        return content_id(asdict(self))

    @property
    def hardware_id(self):
        physical = asdict(self.physical)
        for key in ("generation", "parent"):
            physical.pop(key)
        # Conservative compatibility: topology, material, sensing and actuator limits must match.
        return content_id(physical)

    def instantiate(self):
        from .body import generate_body
        from .schema import Experiment
        return generate_body(Experiment(genome=self.physical), True)

    def describe_phenotype(self):
        body = self.instantiate()
        return {"hardware_id": self.hardware_id, "mass_kg": body.total_mass,
                "degrees_of_freedom": body.model.nv, "geometries": body.model.ngeom,
                "panels": list(body.panel_names), "sensors": body.model.nsite,
                "actuators": body.model.nu, "neighbor_connections": body.model.ntendon,
                "material_stiffness_npm": self.physical.panel_stiffness,
                "policy_id": self.inherited_policy.id}

    def mutate_structure(self, panel_count: int):
        physical = replace(self.physical, panels_per_side=panel_count,
                           generation=self.physical.generation + 1, parent=self.physical.id)
        return replace(self, physical=physical, parents=(self.id,), generation=self.generation + 1,
                       mutation_history=self.mutation_history + (f"manufacturing: panels_per_side {self.physical.panels_per_side} -> {panel_count}",))

    def inherited_child(self, policy: ControlPolicy, validation: dict):
        if not validation.get("accepted") or validation.get("policy_id") != policy.id or validation.get("hardware_id") != self.hardware_id:
            raise ValueError("Heritable acquired knowledge requires matching controlled validation.")
        return replace(self, inherited_policy=policy, parents=(self.id,), generation=self.generation + 1,
                       mutation_history=self.mutation_history + (f"digital inheritance: policy {policy.id}",))

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value["physical"] = Genome(**value["physical"])
        value["inherited_policy"] = ControlPolicy(**value["inherited_policy"])
        return cls(**value)
