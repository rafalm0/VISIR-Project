"""The compiled searches against independent references."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import planner
from common import CONFIG, DIRECTIONS, REPO
from controllers import Oracle
from simulate import sail


def test_cost_to_go_equals_scipy(graph, departure):
    """Backward search on one weather map = SciPy's Dijkstra on the reversed graph."""
    target = graph.port(DIRECTIONS[0][1])
    for column in (0, 37, departure.weather.last_column):
        edge_cost = departure.weather.cost[:, column].astype(np.float64)
        ours = planner.cost_to_go(graph.first_in, graph.in_edge, graph.in_tail, edge_cost, target)
        usable = np.isfinite(edge_cost)
        reverse = csr_matrix((edge_cost[usable], (graph.head[usable], graph.tail[usable])),
                             shape=(graph.n_nodes, graph.n_nodes))
        reference = dijkstra(reverse, directed=True, indices=target)
        assert np.array_equal(np.isfinite(ours), np.isfinite(reference))
        assert np.allclose(ours[np.isfinite(ours)], reference[np.isfinite(reference)], rtol=1e-12, atol=1e-9)


def test_oracle_equals_stored_visir_routes(graph, departure):
    """The time-dependent search with the true weather reproduces the oracle routes stored with the
    data (data/rl_adapted/<graph>/baselines/routes.parquet, validated against VISIR-2 itself)."""
    stored = pd.read_parquet(REPO / CONFIG["data"]["graph_dir"] / "baselines" / "routes.parquet")
    stored = stored[(stored["set"] == CONFIG["data"]["weight_set"]) & (stored.method == "oracle_time")
                    & (stored.atd == departure.atd)].set_index(["start", "arrival"])
    for direction in DIRECTIONS:
        result = sail(Oracle(), departure.voyage(direction))
        reference = stored.loc[direction]
        assert result["reached_port"] == bool(np.isfinite(reference.time_h))
        if result["reached_port"]:
            assert abs(result["time_h"] - reference.time_h) < 1e-9
            assert result["path_visir_ids"] == reference.path_visir_ids


def test_planned_cost_equals_sailed_cost(graph, departure):
    """What the search says the route costs is what the simulation charges when the route is sailed."""
    for direction in DIRECTIONS:
        oracle = Oracle()
        result = sail(oracle, departure.voyage(direction))
        if result["reached_port"]:
            assert abs(oracle.planned_cost - result["time_h"]) < 1e-9
