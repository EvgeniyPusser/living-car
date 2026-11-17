"""Re-run the complete saved physical population experiment and compare canonical output."""
from pathlib import Path
import hashlib
import json
from living_car.empirical_learning import AcceptanceRule
from living_car.population_experiment import PopulationConfig, run_population_experiment

root=Path(__file__).resolve().parents[1]
saved=json.loads((root/'results/population/experiment.json').read_text(encoding='utf-8'))
inputs=dict(saved['config'])
inputs['rule']=AcceptanceRule(**inputs['rule'])
inputs['seeds']=tuple(inputs['seeds'])
replayed=run_population_experiment(PopulationConfig(**inputs),progress=lambda s:print(s,flush=True))
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
result={'identical':digest(saved)==digest(replayed),'saved_sha256':digest(saved),'replayed_sha256':digest(replayed),
        'experiment_id':saved['experiment_id'],'comparison':'Full canonical report: all events, policies, recipients, exact assays and seed-level results.'}
(root/'results/population/REPRODUCIBILITY.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
if not result['identical']:
    raise SystemExit('Population reproduction differs from the saved experiment.')
