"""Individual identity, digital memory and assay lifecycle; physical genes are immutable."""
from dataclasses import dataclass, field
from .cloud_dna import CloudGenome, ControlPolicy
from .empirical_learning import IndividualLearner
from .experience import Experience

@dataclass
class Vehicle:
    id: str
    genome: CloudGenome
    learner: IndividualLearner = field(init=False)
    phenotype: dict = field(init=False)
    lifecycle_state: str = "active_assay_subject"
    transfers: list[dict] = field(default_factory=list)
    policy_history: list[dict] = field(default_factory=list)
    cumulative_assay_energy_j: float = 0.

    def __post_init__(self):
        self.learner = IndividualLearner(self.genome.inherited_policy)
        self.phenotype = self.genome.describe_phenotype()
        self.policy_history.append({"round": 0, "policy_id": self.genome.inherited_policy.id,
                                    "gains": list(self.genome.inherited_policy.gains), "source": "inherited"})

    def observe(self, event: Experience):
        if event.vehicle_id != self.id or event.hardware_id != self.genome.hardware_id:
            raise ValueError("Experience belongs to another individual or physical architecture.")
        self.learner.observe(event)
        self.cumulative_assay_energy_j += event.metrics["total_energy_cost_j"]

    def snapshot(self, round_number: int, rule):
        policy = self.learner.policy(rule)
        self.policy_history.append({"round": round_number, "policy_id": policy.id,
                                    "gains": list(policy.gains), "source": "validated_shared" if self.learner.shared else "individual_experience"})

    def apply(self, patch, validation):
        if patch.kind != "digital_policy":
            raise ValueError("Structural changes require manufacturing/rebuilding and cannot be uploaded to a living vehicle.")
        if patch.hardware_id != self.genome.hardware_id:
            raise ValueError("Incompatible physical architecture.")
        if patch.policy.controller != self.genome.inherited_policy.controller:
            raise ValueError("Incompatible controller schema.")
        if not validation["accepted"] or validation["policy_id"] != patch.policy.id or validation["hardware_id"] != self.genome.hardware_id:
            raise ValueError("Missing or mismatched controlled validation.")
        self.learner.shared = patch.policy
        self.transfers.append({"patch_id": patch.id, "round": patch.round,
                               "donor_vehicle_ids": list(patch.donors), "policy_id": patch.policy.id,
                               "validation_id": validation["id"], "kind": patch.kind})

    def summary(self):
        return {"id": self.id, "genotype_id": self.genome.id, "generation": self.genome.generation,
                "parents": list(self.genome.parents), "mutation_history": list(self.genome.mutation_history),
                "phenotype": self.phenotype, "lifecycle_state": self.lifecycle_state,
                "experience_count": len(self.learner.memory), "transfers": self.transfers,
                "policy_history": self.policy_history, "cumulative_assay_energy_j": self.cumulative_assay_energy_j,
                "experience_ids": [e.id for e in self.learner.memory]}
