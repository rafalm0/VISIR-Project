"""How predictable is the weather from what the ship knows? A diagnostic, not a controller.

    python value_mpc/forecast_skill.py            (after climatology.py; about 2 min)

On the validation days, the speed of 20,000 edges is predicted 1 to 36 hours ahead from the map of
"now" (the departure map and the map 12 hours later) in three ways, and compared with what happened:
    persistence   the speed stays as it is                        (what MPC with persistence assumes)
    usual         the usual speed of that hour and season         (climatology.py)
    blend         usual + exp(-lead / 24 h) * (present anomaly)   (the forecast of controllers.ForecastMPC)
Closed edges count as speed 0.

Output: runs/forecast_skill.csv with, per lead time and method, the root-mean-square error of the
speed [knots] and the share of edges whose open / closed state is predicted wrongly.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import numpy as np
import pandas as pd

from climatology import SLOTS_PER_DAY, first_slot
from controllers import usual_speed_of
from data import Graph, Weather, departures

LEADS_H = [1, 3, 6, 12, 24, 36]
MEMORY_H = 24.0
OPEN_ABOVE = 0.5              # knots, as controllers.ForecastMPC.MIN_SPEED


def main():
    graph = Graph()
    edges = np.sort(np.random.default_rng(0).choice(graph.n_edges, 20000, replace=False))
    length = graph.length_nm[edges, None].astype(np.float32)
    squared, wrong, n = {}, {}, 0
    for atd in departures("val")[::3]:
        weather = Weather(atd)
        with np.errstate(divide="ignore"):
            speed = length / weather.time_h[edges]
        speed[~np.isfinite(speed)] = 0.0
        usual = usual_speed_of(int(atd[4:6]))[edges]
        for now in (0, 24):
            slot_now = (first_slot(atd) + now) % SLOTS_PER_DAY
            for lead in LEADS_H:
                column = now + int(round(lead / weather.dtau_h))
                slot = (first_slot(atd) + column) % SLOTS_PER_DAY
                truth = speed[:, column]
                predictions = {"persistence": speed[:, now], "usual": usual[:, slot],
                               "blend": usual[:, slot] + np.exp(-lead / MEMORY_H) * (speed[:, now] - usual[:, slot_now])}
                for method, predicted in predictions.items():
                    squared[lead, method] = squared.get((lead, method), 0.0) + np.mean((predicted - truth) ** 2)
                    wrong[lead, method] = wrong.get((lead, method), 0.0) + np.mean((predicted >= OPEN_ABOVE) != (truth > 0))
            n += 1
    table = pd.DataFrame([dict(lead_h=lead, method=method, speed_rmse_kn=np.sqrt(squared[lead, method] / n),
                               wrong_open_closed_share=wrong[lead, method] / n) for lead, method in squared])
    table.to_csv(RUNS / "forecast_skill.csv", index=False)
    print(f"{n} maps of {len(edges)} edges")
    print(table.pivot(index="method", columns="lead_h", values="speed_rmse_kn").round(2).to_string())
    print(table.pivot(index="method", columns="lead_h", values="wrong_open_closed_share").round(3).to_string())


if __name__ == "__main__":
    main()
