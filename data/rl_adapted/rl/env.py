"""RoutingEnv: node-by-node ship routing on VISIR-2 edge weights (DESIGN.md, Section 2).

Gymnasium-style interface (reset / step), written as a plain class because the number of
actions changes from node to node (the out-degree is 1..80):

    env = RoutingEnv()
    obs, info = env.reset(atd="20220109_0300", direction=("ITPTO", "FRTLN"))
    while True:
        action = <index into obs["edges"] with obs["mask"][action] True>
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

* Observation: per-candidate feature table built from the weather the ship currently believes:
  the CURRENT weather within its visibility range, older knowledge beyond it, and about the
  future either nothing or, with forecast_noise set, a forecast with a timing error
  (features.py, forecast.py); obs["mask"] marks navigable candidates (action masking).
* Transition: the TRUE time-dependent weights. Entering edge e at elapsed time t [h] uses
  column j = min(int(60 t // Dtau_min), last column), exactly as VISIR's trackMetrics;
  then t += time_h[e, j] and CO2 += co2_t[e, j] (the sailboat has no CO2).
* Cost: the configured objective (common.COST): CO2 for the ferry, sailing time for the sailboat.
* Reward: -cost of the edge / cost_ref, where cost_ref is the snapshot estimate at departure
  (known without future information). Truncation adds -truncation_penalty.
* Truncation: too many legs, too many hours, or no navigable edge at the current node
  (the sailboat is becalmed; VISIR's graph has no "wait" edge).
"""
from common import CONFIG, COST, FORECAST_NOISE, FORECAST_REFRESH_H, VISIBILITY, load_graph_and_weights, port_index
from features import SnapshotFeatures, graph_span_nm, node_unit_vectors
from forecast import Forecast


class RoutingEnv:
    def __init__(self, graph=None, weight_store=None, weight_set=None, visibility=None):
        if graph is None or weight_store is None:
            graph, weight_store = load_graph_and_weights()
        self.graph = graph
        self.store = weight_store
        self.weight_set = weight_set or CONFIG["data"]["weight_set"]
        self.max_legs = CONFIG["episode"]["max_legs"]
        self.max_hours = CONFIG["episode"]["max_hours"]
        self.truncation_penalty = CONFIG["episode"]["truncation_penalty"]
        self.visibility = VISIBILITY if visibility is None else visibility      # may be changed between episodes
        self.forecast_noise = FORECAST_NOISE   # None = no forecast; may also be changed between episodes
        self._unit_vectors = node_unit_vectors(graph)
        self._span_nm = graph_span_nm(self._unit_vectors)
        self._loaded_atd = None                # weights of one departure are kept in memory
        self.weights = None

    # ------------------------------------------------------------------ episode set-up
    def _load_departure(self, atd):
        if atd != self._loaded_atd:
            self.weights = self.store.load(self.weight_set, atd)
            self._loaded_atd = atd
            self._features = {}                # SnapshotFeatures per (arrival port, visibility, forecast noise)
        return self.weights

    def reset(self, atd, direction):
        """Start an episode for departure `atd` ('YYYYMMDD_HHMM') and (start, arrival) port codes."""
        w = self._load_departure(atd)
        self.atd = atd
        self.direction = tuple(direction)
        self.start = port_index(self.graph, direction[0])
        self.target = port_index(self.graph, direction[1])
        key = (self.target, self.visibility, self.forecast_noise)
        if key not in self._features:
            forecast = None
            if self.forecast_noise is not None:
                forecast = Forecast(self.graph, w, self.target, COST, self.forecast_noise, FORECAST_REFRESH_H,
                                    self._span_nm, name=f"{atd}/{self.target}")
            self._features[key] = SnapshotFeatures(self.graph, w, self.target, self.max_legs, COST, self.visibility,
                                                   self._unit_vectors, self._span_nm, forecast)
        self.features = self._features[key]
        self.features.start_voyage()
        self.refs = self.features.references(self.start)

        self.node = self.start
        self.elapsed_h = 0.0
        self.co2_t = 0.0
        self.cost = 0.0                        # accumulated objective (CO2 or time)
        self.legs = 0
        self.path = [self.start]
        self.dtau_min = w["meta"]["Dtau_min"]
        self.last_column = w["time_h"].shape[1] - 1
        return self._observation(), self._info()

    # ------------------------------------------------------------------ dynamics
    def column(self):
        """Weather column used when entering an edge now (VISIR trackMetrics rule)."""
        return min(int((60.0 * self.elapsed_h) // self.dtau_min), self.last_column)

    def _observation(self):
        table, edges, valid = self.features.candidate_table(
            self.node, self.elapsed_h, self.column(), self.legs, self.cost, self.refs)
        self._candidates = edges
        self._valid = valid
        return {"features": table, "edges": edges, "mask": valid}

    def _info(self):
        return {"node": self.node, "elapsed_h": self.elapsed_h, "co2_t": self.co2_t, "cost": self.cost,
                "legs": self.legs, "path": list(self.path), "refs": self.refs}

    def step(self, action):
        """Sail candidate edge number `action` (an index into obs['edges'])."""
        if not self._valid[action]:
            raise ValueError(f"action {action} is masked (edge not navigable now)")
        edge = int(self._candidates[action])
        j = self.column()
        time_on_edge = float(self.weights["time_h"][edge, j])     # TRUE weights
        co2_on_edge = float(self.weights["co2_t"][edge, j]) if self.weights["co2_t"] is not None else 0.0
        cost_on_edge = time_on_edge if COST == "time_h" else co2_on_edge

        self.elapsed_h += time_on_edge
        self.co2_t += co2_on_edge
        self.cost += cost_on_edge
        self.legs += 1
        self.node = int(self.graph.head[edge])
        self.path.append(self.node)

        reward = -cost_on_edge / self.refs["cost_ref"]
        terminated = self.node == self.target
        obs = self._observation()
        truncated = (not terminated) and (self.legs >= self.max_legs or self.elapsed_h >= self.max_hours
                                          or not self._valid.any())
        if truncated:
            reward -= self.truncation_penalty
        return obs, reward, terminated, truncated, self._info()
