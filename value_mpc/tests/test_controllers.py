"""Properties of the controllers that the comparison relies on."""
import numpy as np

from common import DIRECTIONS
from controllers import DeparturePlan, LearnedValueMPC, MPCPersistence, Myopic, Oracle, TrendMPC
from model import ValueCorrection
from simulate import sail


def perturbed_model(seed=0):
    """A network with random (untrained) output weights: it has opinions, unlike a fresh one."""
    import torch
    torch.manual_seed(seed)
    model = ValueCorrection()
    torch.nn.init.normal_(model.net[-1].weight, std=1.0)
    return model.eval()


def test_lam_zero_is_mpc(departure):
    """With lam = 0 the learned controller sails exactly the route of MPC with persistence."""
    for direction in DIRECTIONS:
        mpc = sail(MPCPersistence(), departure.voyage(direction))
        learned = sail(LearnedValueMPC(perturbed_model(), 0.0), departure.voyage(direction))
        assert learned["path_visir_ids"] == mpc["path_visir_ids"]


def test_untrained_network_is_mpc(departure):
    """A fresh network (last layer zero) predicts advantage 0 everywhere: again MPC's route."""
    for direction in DIRECTIONS:
        mpc = sail(MPCPersistence(), departure.voyage(direction))
        learned = sail(LearnedValueMPC(ValueCorrection().eval(), 1.0), departure.voyage(direction))
        assert learned["path_visir_ids"] == mpc["path_visir_ids"]


def test_network_changes_the_route(departure):
    """Sanity check of the two tests above: a network with opinions does change the route."""
    changed = [sail(LearnedValueMPC(perturbed_model(), 1.0), departure.voyage(d))["path_visir_ids"]
               != sail(MPCPersistence(), departure.voyage(d))["path_visir_ids"] for d in DIRECTIONS]
    assert any(changed)


def test_no_controller_beats_the_oracle_by_much(departure):
    """The oracle is VISIR's search, which is not exactly optimal when waiting would pay, so a
    controller may be marginally faster; anything more than 0.5 % would point to an error."""
    for direction in DIRECTIONS:
        oracle = sail(Oracle(), departure.voyage(direction))
        if not oracle["reached_port"]:
            continue
        for controller in (Myopic(), DeparturePlan(), MPCPersistence(), TrendMPC(3.0, 3.0)):
            result = sail(controller, departure.voyage(direction))
            if result["reached_port"]:
                assert result["time_h"] > 0.995 * oracle["time_h"]


def test_trend_mpc_starts_as_mpc(departure):
    """At departure there is no earlier map, so trend MPC's first edge is MPC's first edge."""
    for direction in DIRECTIONS:
        voyage = departure.voyage(direction)
        first = MPCPersistence().choose(voyage)
        assert TrendMPC(3.0, 3.0).choose(departure.voyage(direction)) == first
