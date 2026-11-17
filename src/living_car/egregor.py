"""Controlled collective hypothesis generation; correlations are not treated as approvals."""
from dataclasses import asdict, dataclass
import numpy as np
from .cloud_dna import CloudGenome, CONTEXTS, ControlPolicy, content_id
from .empirical_learning import AcceptanceRule, select_policy
from .experience import Experience
from .physics_backend import Condition, PhysicsBackend

@dataclass(frozen=True)
class KnowledgePatch:
    hardware_id: str
    policy: ControlPolicy
    donors: tuple[str, ...]
    source_events: tuple[str, ...]
    round: int
    kind: str = "digital_policy"

    @property
    def id(self):
        return content_id(asdict(self))

class Egregor:
    def __init__(self, rule: AcceptanceRule):
        self.rule = rule
        self.memory: list[Experience] = []
        self.attempted: set[tuple[str, str]] = set()

    def share(self, events):
        if any(e.phase != "training" or e.cohort != "collective" for e in events):
            raise ValueError("Only this collective's training experience can be pooled.")
        self.memory.extend(events)

    def propose(self, genome: CloudGenome, current: ControlPolicy, round_number: int):
        compatible = [e for e in self.memory if e.hardware_id == genome.hardware_id]
        target, evidence = select_policy(compatible, self.rule, min_vehicles=2)
        patches = []
        # Context-local proposals expose which change failed; a failed edit does not approve another.
        for i, context in enumerate(CONTEXTS):
            if target.gains[i] == current.gains[i]:
                continue
            gains = list(current.gains)
            gains[i] = target.gains[i]
            policy = ControlPolicy(tuple(gains))
            key = (genome.hardware_id, policy.id)
            if key in self.attempted:
                continue
            source = [e for e in compatible if e.context == context and e.action == policy.gains[i]]
            donors = tuple(sorted({e.vehicle_id for e in source}))
            patch = KnowledgePatch(genome.hardware_id, policy, donors, tuple(sorted(e.id for e in source)), round_number)
            patches.append((patch, {"changed_context": context, "observational_evidence": evidence,
                                    "source_vehicle_count": len(donors), "source_event_count": len(source),
                                    "causal_claim": "Provisional hypothesis from paired observations; controlled validation required."}))
        return patches

    def recurring_failures(self):
        rows = []
        for context in CONTEXTS:
            group = [e for e in self.memory if e.context == context]
            if group:
                rows.append({"context": context, "events": len(group), "vehicles": len({e.vehicle_id for e in group}),
                             "protection_constraint_violations": sum(not self.rule.protection_passes(e.metrics, e.reference_metrics) for e in group),
                             "mean_damage": float(np.mean([e.metrics["mean_residual_damage"] for e in group])),
                             "scope": "Within this finite speed-stratified contact assay; not real-world failure incidence."})
        return rows

def validate_patch(patch: KnowledgePatch, genome: CloudGenome, backend: PhysicsBackend,
                   conditions: tuple[Condition, ...], rule: AcceptanceRule):
    if not conditions:
        raise ValueError("Controlled validation requires held-out conditions.")
    if patch.hardware_id != genome.hardware_id or patch.kind != "digital_policy":
        return {"id": content_id({"patch": patch.id, "reason": "incompatible"}), "accepted": False,
                "policy_id": patch.policy.id, "hardware_id": genome.hardware_id, "cases": [], "reason": "Incompatible or physically infeasible update."}
    cases = []
    for condition in conditions:
        reference = backend.evaluate(genome, genome.inherited_policy.action(condition.context), condition)
        candidate = backend.evaluate(genome, patch.policy.action(condition.context), condition)
        cases.append({"condition_id": condition.id, "condition": asdict(condition),
                      "reference_trial_id": reference.id, "candidate_trial_id": candidate.id,
                      "reference": reference.metrics, "candidate": candidate.metrics,
                      "constraints_pass": rule.passes(candidate.metrics, reference.metrics),
                      "damage_change": candidate.metrics["mean_residual_damage"] - reference.metrics["mean_residual_damage"]})
    mean_delta = float(np.mean([r["damage_change"] for r in cases]))
    accepted = all(c["constraints_pass"] for c in cases) and mean_delta < -rule.min_mean_damage_reduction
    result = {"accepted": accepted, "policy_id": patch.policy.id, "hardware_id": genome.hardware_id,
              "cases": cases, "mean_damage_change": mean_delta, "rule": asdict(rule),
              "validation_pass_fraction": sum(c["constraints_pass"] for c in cases) / len(cases),
              "confidence_interpretation": "Finite model checks, not a posterior probability or real-world safety confidence.",
              "reason": "Controlled damage reduction within declared non-inferiority margins." if accepted else "No eligible improvement or at least one validation constraint failed."}
    result["id"] = content_id(result)
    return result
