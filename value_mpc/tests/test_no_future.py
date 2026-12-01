"""No controller input may depend on weather that has not happened yet."""
import copy

import numpy as np
import pytest

from common import DIRECTIONS
from controllers import MPCPersistence
from features import feature_table, shortlist
from simulate import FutureWeatherError, ShipKnowledge, sail


def test_asking_for_a_later_map_raises(graph, departure):
    knowledge = ShipKnowledge(graph, departure.weather, graph.port(DIRECTIONS[0][1]))
    knowledge.observe(10)
    knowledge.weather_map(10)
    knowledge.cost_to_go(4)
    for request in (lambda: knowledge.weather_map(11), lambda: knowledge.cost_to_go(11),
                    lambda: knowledge.cost_of(np.array([0, 1]), 50), lambda: knowledge.time_of(np.array([0]), 11)):
        with pytest.raises(FutureWeatherError):
            request()


def test_features_do_not_change_when_the_future_is_scrambled(graph, departure):
    """Record the features along an MPC voyage. Then, state by state, replace every weather column
    after the present one by noise and compute the features again from scratch: they must be
    identical, bit for bit."""
    direction = DIRECTIONS[0]
    recorded = []

    def record(voyage):
        edges, estimates = shortlist(voyage)
        if len(edges):
            recorded.append((voyage.node, voyage.elapsed_h, voyage.legs, voyage.column, edges.copy(),
                             feature_table(voyage, edges, estimates)))

    sail(MPCPersistence(), departure.voyage(direction), on_decision=record)
    assert len(recorded) > 10
    random = np.random.default_rng(0)
    for node, elapsed_h, legs, column, edges, table in recorded[::5]:
        weather = copy.copy(departure.weather)
        scrambled = departure.weather.time_h.copy()
        future = scrambled[:, column + 1:]
        future[:] = random.uniform(0.1, 9.0, size=future.shape).astype(np.float32)
        future[random.random(future.shape) < 0.3] = np.nan
        weather.time_h = weather.cost = scrambled
        knowledge = ShipKnowledge(graph, weather, graph.port(direction[1]))
        from simulate import Voyage
        voyage = Voyage(graph, weather, knowledge, direction)
        voyage.node, voyage.elapsed_h, voyage.legs = node, elapsed_h, legs
        knowledge.observe(column)
        edges_again, estimates_again = shortlist(voyage)
        assert np.array_equal(edges_again, edges)
        assert np.array_equal(feature_table(voyage, edges_again, estimates_again), table)
