"""Actual finite-action online learning from paired physical observations, not neural AI.

The decision rule is constrained damage minimization; separate physical objectives remain visible.
"""
from dataclasses import asdict, dataclass
import numpy as np
from .cloud_dna import ACTIONS, CONTEXTS, ControlPolicy
from .experience import Experience

@dataclass(frozen=True)
class AcceptanceRule:
    max_force_increase_fraction: float = .05
    max_peak_acceleration_increase_g: float = .05
    max_energy_increase_fraction: float = .05
    max_intrusion_m: float = .001
    min_mean_damage_reduction: float = 1e-5

    def __post_init__(self):
        if not all(np.isfinite(v) and v >= 0 for v in asdict(self).values()):
            raise ValueError("Acceptance margins must be finite and nonnegative.")

    def protection_passes(self, m: dict, ref: dict):
        return (m["peak_contact_force_n"] <= ref["peak_contact_force_n"] * (1 + self.max_force_increase_fraction) + 1e-8
                and m["peak_passenger_acceleration_g"] <= ref["peak_passenger_acceleration_g"] + self.max_peak_acceleration_increase_g + 1e-8
                and m["max_protected_intrusion_m"] <= self.max_intrusion_m)

    def passes(self, m: dict, ref: dict):
        return (self.protection_passes(m, ref)
                and m["total_energy_cost_j"] <= ref["total_energy_cost_j"] * (1 + self.max_energy_increase_fraction) + 1.)

def differences(event: Experience):
    m, r = event.metrics, event.reference_metrics
    return {"damage": m["mean_residual_damage"] - r["mean_residual_damage"],
            "force_ratio": m["peak_contact_force_n"] / max(r["peak_contact_force_n"], 1.) - 1,
            "acceleration_g": m["peak_passenger_acceleration_g"] - r["peak_passenger_acceleration_g"],
            "energy_ratio": (m["total_energy_cost_j"] - r["total_energy_cost_j"]) / max(1., r["total_energy_cost_j"]),
            "energy_j": m["total_energy_cost_j"], "intrusion_m": m["max_protected_intrusion_m"]}

def select_policy(events: list[Experience], rule: AcceptanceRule, min_vehicles: int = 1) -> tuple[ControlPolicy, list[dict]]:
    if any(e.phase != "training" for e in events):
        raise ValueError("Validation/test outcomes cannot enter a learning memory.")
    gains = []
    evidence = []
    for context in CONTEXTS:
        candidates = []
        for action in ACTIONS:
            group = [e for e in events if e.context == context and e.action == action]
            vehicles = sorted({e.vehicle_id for e in group})
            conditions = sorted({e.condition_id for e in group})
            if len(vehicles) < min_vehicles:
                continue
            deltas = [differences(e) for e in group]
            means = {key: float(np.mean([d[key] for d in deltas])) for key in deltas[0]}
            feasible = (max(d["force_ratio"] for d in deltas) <= rule.max_force_increase_fraction + 1e-8
                        and max(d["acceleration_g"] for d in deltas) <= rule.max_peak_acceleration_increase_g + 1e-8
                        and max(d["energy_ratio"] for d in deltas) <= rule.max_energy_increase_fraction + .001
                        and max(d["intrusion_m"] for d in deltas) <= rule.max_intrusion_m)
            row = {"context": context, "action": action, "samples": len(group), "vehicles": vehicles,
                   "conditions": conditions, "paired_mean_changes": means, "eligible": feasible,
                   "source_event_ids": sorted(e.id for e in group)}
            evidence.append(row)
            if feasible:
                candidates.append(row)
        if candidates:
            # Declared lexicographic preference; never disguise it as an aggregate fitness score.
            winner = min(candidates, key=lambda x: (x["paired_mean_changes"]["damage"], x["paired_mean_changes"]["energy_j"], x["action"]))
            gains.append(winner["action"])
        else:
            gains.append(.9)
    return ControlPolicy(tuple(gains)), evidence

class IndividualLearner:
    def __init__(self, inherited: ControlPolicy):
        self.memory: list[Experience] = []
        self.inherited = inherited
        self.shared: ControlPolicy | None = None

    def observe(self, event: Experience):
        if event.phase != "training":
            raise ValueError("Only training observations are learnable.")
        self.memory.append(event)

    def policy(self, rule):
        if self.shared is not None:
            return self.shared
        return select_policy(self.memory, rule)[0] if self.memory else self.inherited

    def choose(self, context, rule, rng, epsilon, first_round=False):
        explore = first_round or rng.random() < epsilon
        if not explore:
            return self.policy(rule).action(context), False
        counts = {a: sum(e.context == context and e.action == a for e in self.memory) for a in ACTIONS}
        least = min(counts.values())
        options = [a for a in ACTIONS if counts[a] == least]
        return float(rng.choice(options)), True
