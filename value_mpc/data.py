"""The routing graph, the time-dependent edge weights of one departure, and the data split.

The data were exported from VISIR-2 (data/rl_adapted/<graph>/, read only):

    graph/node_location.npz   node ids and positions
    graph/edges.npy           one row per directed edge: (tail node id, head node id)
    graph/edgeLengths.npz     edge lengths [nautical miles]
    weights/<set>/<departure>.npz
        time_h[e, j]   hours needed to sail edge e when it is entered in weather column j, i.e. at
                       departure + j * Dtau (Dtau = 30 min); NaN = the edge cannot be sailed then
                       (for the sailboat: the wind does not allow that heading)
        co2_t[e, j]    tonnes of CO2 on the edge (ferry only)

Conventions used everywhere in this folder
* Nodes are numbered 0..N-1 in the order of node_location.npz; `graph.node_id[v]` is VISIR's id.
* Edge e goes from node `graph.tail[e]` to node `graph.head[e]`.
* The edges leaving node v are  graph.out_edge[graph.first_out[v] : graph.first_out[v + 1]]
  (the edges entering v:        graph.in_edge[graph.first_in[v]  : graph.first_in[v + 1]]).
  These flat arrays are what the compiled planner works on (planner.py).
"""
import json

import numpy as np
import pandas as pd

from common import CONFIG, COST_KEY, REPO


class Graph:
    def __init__(self, graph_dir=None):
        folder = (REPO / (graph_dir or CONFIG["data"]["graph_dir"])) / "graph"
        nodes = np.load(folder / "node_location.npz")
        self.node_id = nodes["node"].astype(np.int64)
        self.lat, self.lon = nodes["lat"].astype(float), nodes["lon"].astype(float)
        self.index_of = {int(node_id): v for v, node_id in enumerate(self.node_id)}

        edges = np.load(folder / "edges.npy")
        self.tail = np.array([self.index_of[int(a)] for a in edges[:, 0]], dtype=np.int64)
        self.head = np.array([self.index_of[int(b)] for b in edges[:, 1]], dtype=np.int64)
        self.length_nm = np.load(folder / "edgeLengths.npz")["edges_lengths"].astype(float)
        self.n_nodes, self.n_edges = len(self.node_id), len(edges)

        # outgoing edges of every node, in the order of the edge list (a stable sort keeps it)
        self.out_edge = np.argsort(self.tail, kind="stable")
        self.first_out = np.searchsorted(self.tail[self.out_edge], np.arange(self.n_nodes + 1))
        self.out_head = self.head[self.out_edge]
        # incoming edges of every node, for the backward search of the cost-to-go
        self.in_edge = np.argsort(self.head, kind="stable")
        self.first_in = np.searchsorted(self.head[self.in_edge], np.arange(self.n_nodes + 1))
        self.in_tail = self.tail[self.in_edge]

        # node positions scaled to -1..1 across the graph (a feature of the learned correction)
        self.east = 2 * (self.lon - self.lon.min()) / (self.lon.max() - self.lon.min()) - 1
        self.north = 2 * (self.lat - self.lat.min()) / (self.lat.max() - self.lat.min()) - 1

    def edges_from(self, node):
        """Edges leaving `node`."""
        return self.out_edge[self.first_out[node]:self.first_out[node + 1]]

    def port(self, code):
        """Node of a port code of the configuration file, e.g. "GRMON"."""
        return self.index_of[int(CONFIG["ports"][code])]


class Weather:
    """The true edge weights of one departure. Controllers do not get this object: they see the
    weather through simulate.ShipKnowledge, which only shows columns up to the present."""

    def __init__(self, departure):
        folder = REPO / CONFIG["data"]["graph_dir"] / "weights" / CONFIG["data"]["weight_set"]
        with np.load(folder / f"{departure}.npz") as archive:
            self.time_h = archive["time_h"]                                    # [edge, column], float32
            self.cost = archive[COST_KEY] if COST_KEY != "time_h" else self.time_h
            meta = json.loads(str(archive["meta"]))
        self.departure = departure
        self.dtau_min = float(meta["Dtau_min"])
        self.dtau_h = self.dtau_min / 60.0
        self.last_column = self.time_h.shape[1] - 1


def load_split():
    """Table with one row per departure: atd ("YYYYMMDD_HHMM"), week, season, split (train / val / test)."""
    return pd.read_csv(REPO / CONFIG["split_file"])


def departures(split=None):
    """Departures of one split ("train", "val", "test"), or all of them."""
    table = load_split()
    return list(table.atd if split is None else table.atd[table.split == split])
