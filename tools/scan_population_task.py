"""Development assay of a bounded digital controller parameter; no selection outcome hardcoded."""
import json
from living_car.schema import Experiment
from living_car.simulation import simulate
for speed in (.7, 1., 1.3):
    for action in (0., .3, .6, .9):
        r=simulate(Experiment(speed_mps=speed,duration_s=2.,sample_every=100,control_scale=action),True)
        m=r.metrics
        print(json.dumps({'speed':speed,'action':action,**{k:m[k] for k in ['mean_residual_damage','peak_passenger_acceleration_g','peak_contact_force_n','total_energy_cost_j']}}),flush=True)
