"""Typed individual experience and a local, auditable collective repository."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import sqlite3
from .cloud_dna import content_id

@dataclass(frozen=True)
class Experience:
    vehicle_id: str
    genotype_id: str
    hardware_id: str
    cohort: str
    seed: int
    round: int
    condition_id: str
    context: str
    action: float
    trial_id: str
    reference_trial_id: str
    metrics: dict
    reference_metrics: dict
    before: dict
    after: dict
    phase: str = "training"
    condition: dict = field(default_factory=dict)
    exploration: bool = False
    schema_version: int = 1

    def __post_init__(self):
        if self.phase not in ("training", "validation", "test") or self.cohort not in ("isolated", "collective") or self.schema_version != 1:
            raise ValueError("Invalid experience schema or provenance.")

    @property
    def id(self):
        return content_id(asdict(self))

class ExperienceRepository:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS cloud_genomes(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS population_trials(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS population_events(id TEXT PRIMARY KEY, run_id TEXT, vehicle_id TEXT, phase TEXT, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS population_decisions(id TEXT PRIMARY KEY, run_id TEXT, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS population_reports(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        """)

    def _put(self, table, key, payload):
        self.connection.execute(f"INSERT OR REPLACE INTO {table}(id,payload) VALUES(?,?)", (key, json.dumps(payload, sort_keys=True, allow_nan=False)))

    def save_genome(self, genome):
        self._put("cloud_genomes", genome.id, asdict(genome))

    def save_trial(self, trial):
        self._put("population_trials", trial.id, asdict(trial))

    def save_event(self, run_id: str, event: Experience):
        self.connection.execute("INSERT OR REPLACE INTO population_events VALUES(?,?,?,?,?)",
                                (content_id({"run":run_id,"event":event.id}), run_id, event.vehicle_id, event.phase, json.dumps(asdict(event), sort_keys=True, allow_nan=False)))

    def training_events(self, run_id: str):
        rows = self.connection.execute("SELECT payload FROM population_events WHERE run_id=? AND phase='training' ORDER BY vehicle_id,id", (run_id,))
        return [Experience(**json.loads(row[0])) for row in rows]

    def save_decision(self, run_id, decision):
        self.connection.execute("INSERT OR REPLACE INTO population_decisions VALUES(?,?,?)",
                                (content_id({"run": run_id, "decision": decision}), run_id, json.dumps(decision, sort_keys=True, allow_nan=False)))

    def save_report(self, report):
        self._put("population_reports", report["experiment_id"], report)

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, error_type, *_):
        if error_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        self.close()
