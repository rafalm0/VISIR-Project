"""Simple loaders for the exported VISIR-2 edge weights (data/rl_adapted/<graph>/).

    from rl_data import VisirGraph, WeightStore
    g  = VisirGraph("data/rl_adapted/Tyrrhenian_nu04_inv012_T06")
    ws = WeightStore(g.root)
    w  = ws.load("unizd_Ferry__P070__Fcu-wa", "20220109_0300")   # dict: time_h, co2_t, times, Dtau_h, meta
    s, t = g.ports("ITPTO", "FRTLN")                               # node indices (0..N-1)

Conventions
* Nodes are re-indexed 0..N-1 in the order of graph/node_location.npz; `g.node_ids[i]` is the
  VISIR grid id of node i, `g.idx[visir_id]` the reverse map.
* Edge e (row e of every weight array) goes from `g.tail[e]` to `g.head[e]` (node indices);
  `g.out_edges[v]` lists the edges leaving node v, in the graph's edge order (as VISIR's
  NetworkX graph iterates them).
* `time_h[e, j]` = hours to sail edge e when entering it at ATD + j*Dtau; NaN = not navigable.
  `co2_t` is None for the sailboat (identically zero).
Deliberately simple: whole arrays are loaded with np.load (no memory mapping or caching).
"""
import json
from pathlib import Path

import numpy as np

ISO = "%Y-%m-%dT%H:%M:%SZ"


class VisirGraph:
    def __init__(self, graph_dir):
        self.root = Path(graph_dir)
        gdir = self.root / "graph"
        self.meta = json.load(open(gdir / "graph_meta.json"))
        nodes = np.load(gdir / "node_location.npz")
        self.node_ids = nodes["node"].astype(np.int64)
        self.lat, self.lon = nodes["lat"], nodes["lon"]
        self.idx = {int(n): i for i, n in enumerate(self.node_ids)}
        edges = np.load(gdir / "edges.npy")
        self.edges_visir = edges
        self.tail = np.array([self.idx[int(a)] for a in edges[:, 0]], dtype=np.int64)
        self.head = np.array([self.idx[int(b)] for b in edges[:, 1]], dtype=np.int64)
        self.length_nm = np.load(gdir / "edgeLengths.npz")["edges_lengths"]
        self.n_nodes, self.n_edges = len(self.node_ids), len(edges)
        order = np.argsort(self.tail, kind="stable")              # keeps edge order within a node
        bounds = np.searchsorted(self.tail[order], np.arange(self.n_nodes + 1))
        self.out_edges = [order[bounds[v]:bounds[v + 1]] for v in range(self.n_nodes)]
        self.edge_of = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(self.tail, self.head))}
        self.graph_namelist = self.meta["graph_namelist"]

    def node_of_coords(self, lat, lon):
        """Nearest node, exactly as VISIR's Utilita.utils.get_node_ID (geo_dist argmin)."""
        from Utilita.utils import geo_dist
        d = [geo_dist([lat, lon], k) for k in zip(self.lat, self.lon)]
        return int(np.argmin(d))

    def ports(self, start_code, arrival_code):
        """Node indices of two harbours (codes as in __data/harbours/harbours_DB.csv)."""
        from Utilita.read_namelists import get_harb_coords
        return tuple(self.node_of_coords(*get_harb_coords(c)) for c in (start_code, arrival_code))

    def path_edges(self, path):
        """Edge indices of a node-index path."""
        return [self.edge_of[(int(u), int(v))] for u, v in zip(path[:-1], path[1:])]

    def visir_path(self, path):
        """Node-index path -> VISIR grid ids."""
        return [int(self.node_ids[v]) for v in path]


class WeightStore:
    def __init__(self, graph_dir):
        self.root = Path(graph_dir)

    def sets(self):
        """Weight sets, e.g. 'unizd_Ferry__P070__Fcu-wa'."""
        return sorted(p.name for p in (self.root / "weights").iterdir() if p.is_dir())

    def departures(self, weight_set):
        return sorted(p.stem for p in (self.root / "weights" / weight_set).glob("*.npz"))

    def load(self, weight_set, atd):
        z = np.load(self.root / "weights" / weight_set / f"{atd}.npz")
        meta = json.loads(str(z["meta"]))
        return dict(time_h=z["time_h"], co2_t=z["co2_t"] if "co2_t" in z.files else None,
                    times=z["times"], meta=meta, Dtau_h=meta["Dtau_min"] / 60.0)

    def load_fields(self, vessel, forcing, atd):
        z = np.load(self.root / "fields" / f"{vessel}__{forcing}" / f"{atd}.npz")
        return {k: z[k] for k in z.files if k != "meta"}
