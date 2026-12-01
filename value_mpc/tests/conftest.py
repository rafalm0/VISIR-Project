"""Shared fixtures: the graph and the weather of two departure days (read from the exported data)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # value_mpc/
import common                                                                        # noqa: F401  (thread settings first)

import pytest

from data import Graph
from simulate import Departure

DAYS = ["20220115_0300", "20220610_0300"]          # a winter and a summer departure


@pytest.fixture(scope="session")
def graph():
    return Graph()


@pytest.fixture(scope="session", params=DAYS)
def departure(request, graph):
    return Departure(graph, request.param)


@pytest.fixture(params=common.DIRECTIONS, ids=lambda direction: "-".join(direction))
def direction(request):
    return request.param
