"""Reproducible research artifacts and static Evolution Lab data from actual Python results."""
from pathlib import Path
import csv
import json
import numpy as np
from matplotlib.figure import Figure
from .pareto import OBJECTIVES

LABELS = {
    "mean_residual_damage": "Residual damage proxy", "peak_contact_force_n": "Peak contact force · N",
    "peak_passenger_acceleration_g": "Peak cabin acceleration · g", "rms_passenger_acceleration_g": "RMS cabin acceleration · g",
    "max_protected_intrusion_m": "Protected-volume encroachment · m", "total_energy_cost_j": "Adaptation + repair energy · J",
    "damage_curve_auc": "Damage learning-curve mean area", "test_protection_violations": "Test protection-envelope violations",
}

def report_markdown(report):
    lines = ["# Cloud DNA — Phase 1 results", "", f"Experiment `{report['experiment_id']}`.", "",
             "Concept: Evgenii Bogomazov-Pusser · Living Things / Cloud DNA.", "",
             f"{report['config']['population_size']} vehicles per cohort; {report['config']['rounds']} training rounds; independent training seeds {report['config']['seeds']}.",
             "Equal founder hardware and paired environmental sequences. Each cohort acquires the same number of training observations.", "",
             "| Separate measure | Isolated | Collective | Collective − isolated | Paired 95% bootstrap interval |", "|---|---:|---:|---:|---|"]
    for key, change in report["paired_changes_collective_minus_isolated"].items():
        values = {}
        for cohort in ("isolated", "collective"):
            values[cohort] = float(np.mean([r["cohorts"][cohort]["test_metrics"][key] if key in OBJECTIVES else r["cohorts"][cohort][key] for r in report["replicates"]]))
        interval = change["ci95"]
        ci = "not estimable" if interval is None else f"[{interval[0]:.6g}, {interval[1]:.6g}]"
        lines.append(f"| {LABELS[key]} | {values['isolated']:.6g} | {values['collective']:.6g} | {change['mean']:+.6g} | {ci} |")
    lines += ["", f"Accepted recommendations: **{report['accepted_recommendations']}**. Rejected: **{report['rejected_recommendations']}**. Digital transfer applications: **{report['transfer_applications']}**.",
              "", "## Interpretation", "",
              "This is an exploratory finite-model comparison, not proof of general collective intelligence, biological evolution or automotive safety.",
              "Damage is the declared preference after applying protection and energy constraints. A lower damage proxy can accompany a higher contact peak; the table preserves that trade-off.",
              "The acceptance rule permits at most 5% greater peak force, 0.05 g greater peak acceleration, 5% plus 1 J greater energy, and 1 mm intrusion. These are model-study margins, not certified safety limits.",
              "The protocol was designed after an exploratory action scan at training speeds 0.7, 1.0 and 1.3 m/s. Final-test speeds were not used to choose patches.",
              "Bootstrap intervals resample paired seed-level cohort means. Vehicles and cached identical physical conditions are not treated as independent crashes. With three seeds, intervals are exploratory and do not establish real-world generalization.",
              "The collective arm also receives controlled validation. This is a bundled sharing-plus-validation comparison, not a causal isolation of sharing alone under matched total compute.",
              "", "## Compute and exposure budget", "",
              f"Unique exact MuJoCo assays: {report['compute']['unique_exact_assays']}. Total requested trials including repeated deterministic conditions: {report['compute']['trial_requests']}.", ""]
    for r in report["replicates"]:
        a, b = r["cohorts"]["isolated"], r["cohorts"]["collective"]
        lines.append(f"- Seed {r['seed']}: training acquisitions {a['training_event_count']} vs {b['training_event_count']}; paired physical requests {a['training_trial_requests']} vs {b['training_trial_requests']}; collective validation overhead {b['validation_trial_requests']} requests.")
    lines += ["", "## Accepted and rejected knowledge", ""]
    for r in report["replicates"]:
        for d in r["recommendations"]:
            state = "ACCEPTED" if d["validation"]["accepted"] else "REJECTED"
            lines.append(f"- Seed {r['seed']}, round {d['round']}, {state}: policy {d['policy']['gains']}; sources {len(d['donors'])} vehicles; recipients {len(d['recipient_ids'])}. {d['validation']['reason']}")
    lines += ["", "## Phase boundaries", "", "Completed: population experiment A/B, individual memory, collective hypotheses, controlled digital transfer, versioned genotype/phenotype provenance and static Evolution Lab.",
              "Not claimed complete: multigeneration experiments C/D, recombination/NSGA-II evolution engine, neural PyTorch controller, accelerated wear/lifetime model, Chrono/Radioss integration. Structural mutation and digital-child schemas are foundations only.",
              "", "## Limitations", ""]
    lines += [f"- {line}" for line in report["limitations"]]
    return "\n".join(lines) + "\n"

def plot_population(report, destination):
    fig = Figure(figsize=(13, 8), facecolor="#101920", layout="constrained")
    axes = fig.subplots(2, 3)
    fields = ("mean_residual_damage", "total_energy_cost_j", "peak_passenger_acceleration_g",
              "peak_contact_force_n", "rms_passenger_acceleration_g")
    for ax, field in zip(axes.flat, fields):
        for cohort, color in (("isolated", "#bac3cd"), ("collective", "#80dec1")):
            curves = [[p[field] for p in r["cohorts"][cohort]["learning_curve"]] for r in report["replicates"]]
            ys = np.array(curves)
            xs = np.arange(ys.shape[1])
            ax.plot(xs, ys.mean(axis=0), label=cohort, color=color)
            ax.fill_between(xs, ys.min(axis=0), ys.max(axis=0), color=color, alpha=.13)
        ax.set_title(LABELS[field], color="white", fontsize=10, loc="left")
        ax.set_xlabel("Acquisition round (evaluation is post hoc)", fontsize=8, color="#9ab1b5")
    ax = axes.flat[5]
    for cohort, color in (("isolated", "#bac3cd"), ("collective", "#80dec1")):
        rows = [v["test_metrics"] for r in report["replicates"] for v in r["cohorts"][cohort]["vehicles"]]
        ax.scatter([x["total_energy_cost_j"] for x in rows], [x["mean_residual_damage"] for x in rows], label=cohort, color=color, alpha=.45, s=20)
    ax.set_title("Separate objectives · final-test population", color="white", fontsize=10, loc="left")
    ax.set_xlabel("Energy · J", color="#9ab1b5", fontsize=8)
    ax.set_ylabel("Damage proxy", color="#9ab1b5", fontsize=8)
    for ax in axes.flat:
        ax.set_facecolor("#101920")
        ax.tick_params(colors="#9ab1b5", labelsize=8)
        ax.grid(alpha=.12)
        for spine in ax.spines.values(): spine.set_color("#30434c")
    axes[0, 0].legend(frameon=False, labelcolor="white", fontsize=8)
    fig.suptitle("Living Car / Cloud DNA — isolated and collective learning", color="white", fontsize=15)
    fig.text(.01, .002, "Actual Python/MuJoCo results · bands: min/max across seeds, not confidence intervals · hypothetical physical model", color="#99aeb5", fontsize=8)
    fig.savefig(destination, dpi=160)

def write_population_report(report, output, publish_data=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "RESULTS.md").write_text(report_markdown(report), encoding="utf-8")
    with (output / "events.jsonl").open("w", encoding="utf-8") as stream:
        for event in report["events"]:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    with (output / "vehicles.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "cohort", "vehicle_id", "genotype_id", "transfers", *OBJECTIVES])
        writer.writeheader()
        for r in report["replicates"]:
            for cohort, group in r["cohorts"].items():
                for v in group["vehicles"]:
                    writer.writerow({"seed": r["seed"], "cohort": cohort, "vehicle_id": v["id"],
                                     "genotype_id": v["genotype_id"], "transfers": len(v["transfers"]), **{k: v["test_metrics"][k] for k in OBJECTIVES}})
    plot_population(report, output / "comparison.png")
    if publish_data:
        path = Path(publish_data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("globalThis.LIVING_CAR_POPULATION = " + json.dumps(report, separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf-8")
