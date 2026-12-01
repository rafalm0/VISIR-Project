"""The forecast of unknown quality (forecast.py) and the controllers that use it (trust.py)."""
import numpy as np
import pytest

from common import REPO
from controllers import MPCPersistence, Oracle
from forecast import Forecast, forecast_costs
from simulate import sail
from trust import EVIDENCE, MPCOnForecast, SkillTrustMPC, TrustMPC, TrustNet, LearnedTrustMPC, evidence, rate_candidates


def test_a_perfect_forecast_gives_the_oracle_route(departure, direction):
    oracle = sail(Oracle(), departure.voyage(direction))
    forecast = sail(MPCOnForecast(), departure.voyage(direction, noise=0.0))
    assert forecast["path_visir_ids"] == oracle["path_visir_ids"]
    assert forecast["time_h"] == pytest.approx(oracle["time_h"], rel=1e-12)


def test_no_trust_is_mpc_with_persistence(departure, direction):
    mpc = sail(MPCPersistence(), departure.voyage(direction))
    blend = sail(TrustMPC(0.0), departure.voyage(direction, noise=2.0))
    assert blend["path_visir_ids"] == mpc["path_visir_ids"]


def test_directed_search_gives_the_same_costs_as_the_plain_search(graph, departure, direction):
    """The lower bound only directs the search: the route costs must not change."""
    voyage = departure.voyage(direction, noise=1.0)
    forecast, weather = voyage.forecast, voyage.weather
    rng = np.random.default_rng(0)
    nodes = rng.choice(np.flatnonzero(np.isfinite(forecast.at_least)), 40, replace=False)
    start_h = rng.uniform(0.0, 30.0, len(nodes))
    arguments = (graph.first_out, graph.out_edge, graph.out_head, weather.time_h, weather.cost, forecast.clock(12),
                 12, nodes, start_h, voyage.target, weather.dtau_h)
    directed = forecast_costs(*arguments, forecast.at_least)
    plain = forecast_costs(*arguments, np.zeros(graph.n_nodes))
    assert np.array_equal(np.isfinite(directed), np.isfinite(plain))
    assert np.allclose(directed[np.isfinite(plain)], plain[np.isfinite(plain)], rtol=1e-12, atol=0.0)


def test_the_error_pattern_is_the_same_for_every_sigma(graph, departure, direction):
    target = graph.port(direction[1])
    small, large = Forecast(graph, departure.weather, target, 0.5), Forecast(graph, departure.weather, target, 4.0)
    assert np.allclose((small.clock(24) - 1.0) * 8.0, large.clock(24) - 1.0)
    assert not np.allclose(small.clock(0), small.clock(24))        # a new pattern with every issue


def test_skill_measures_the_quality_of_the_forecast(graph, departure, direction):
    target = graph.port(direction[1])
    skill = [Forecast(graph, departure.weather, target, noise).skill(4, 16) for noise in (0.0, 0.5, 8.0)]
    assert skill[0] == pytest.approx(1.0)
    assert skill[0] > skill[1] > skill[2]
    with pytest.raises(ValueError):
        Forecast(graph, departure.weather, target, 1.0).skill(16, 16)


def test_evidence_at_departure_and_later(departure, direction):
    voyage = departure.voyage(direction, noise=1.0)
    controller = SkillTrustMPC()
    controller.start(voyage)
    edges, q_pers, q_fc, _ = rate_candidates(voyage)
    at_departure = dict(zip(EVIDENCE, evidence(voyage, q_pers, q_fc)))
    assert at_departure["checked"] == 0.0 and at_departure["skill_last"] == 0.0
    while voyage.column == 0:
        voyage.sail(controller.choose(voyage))
    edges, q_pers, q_fc, _ = rate_candidates(voyage)
    later = dict(zip(EVIDENCE, evidence(voyage, q_pers, q_fc)))
    assert later["checked"] == 1.0 and -1.0 <= later["skill_last"] <= 1.0


def test_an_untrained_network_trusts_both_models_equally(departure, direction):
    half = sail(TrustMPC(0.5), departure.voyage(direction, noise=1.0))
    untrained = sail(LearnedTrustMPC(TrustNet().eval()), departure.voyage(direction, noise=1.0))
    assert untrained["path_visir_ids"] == half["path_visir_ids"]


def test_first_trial_voyages_are_reproduced(departure, direction):
    """MPC on the forecast sails the same route as in the first trial (same forecast, written again here)."""
    import pandas as pd
    file = REPO / "data/rl_adapted/rl/runs_sailboat/forecast_sweep.parquet"
    if not file.exists():
        pytest.skip("results of the first trial are not on this machine")
    old = pd.read_parquet(file)
    old = old[(old.atd == departure.atd) & (old.start == direction[0])]
    for noise in (0.5, 4.0):
        row = sail(MPCOnForecast(), departure.voyage(direction, noise=noise))
        assert row["path_visir_ids"] == old[old.forecast_noise == noise].path_visir_ids.iloc[0]
