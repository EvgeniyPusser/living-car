"""Non-dominated sorting of separate physical objectives; no scalar fitness."""
OBJECTIVES = ("mean_residual_damage", "peak_contact_force_n", "peak_passenger_acceleration_g",
              "rms_passenger_acceleration_g", "max_protected_intrusion_m", "total_energy_cost_j")

def dominates(left, right, tolerance=1e-10):
    return all(left[k] <= right[k] + tolerance for k in OBJECTIVES) and any(left[k] < right[k] - tolerance for k in OBJECTIVES)

def nondominated_indices(rows):
    return [i for i, row in enumerate(rows) if not any(j != i and dominates(other, row) for j, other in enumerate(rows))]
