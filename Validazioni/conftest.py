"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Pytest configuration for the VISIR-2 test suite (housed under Validazioni/).

Adds the repository root to sys.path so tests can import top-level
packages (`Utilita`, `_a_Grafi`, `_b_Campi`, `_c_Pesi`, `_d_Tracce`,
`Navi`, `Validazioni`) without the boilerplate that each ad-hoc test
script was previously doing manually.
"""
import logging
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# Mute known-chatty third-party loggers that emit at INFO level inside the
# pipeline (dicttoxml prints per-key tracing — thousands of lines per Tracce
# run). Users running `pytest --log-cli-level=INFO` should still see the
# `visir` logger emissions, just not the third-party noise.
for _noisy in ('dicttoxml', 'matplotlib', 'PIL', 'fiona', 'rasterio',
               'urllib3', 'asyncio'):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# `streamlit.testing.v1.AppTest` drives the app outside a script-run thread, so
# Streamlit logs "missing ScriptRunContext!" at WARNING on every rerun — 20+
# lines per GUI smoke-test session, burying the per-test PASSED lines. Its own
# message says to ignore it in bare mode. A level clamp does not survive, since
# Streamlit reconfigures its loggers when AppTest starts, so drop the record by
# message instead.
class _DropBareModeScriptRunContext(logging.Filter):
    """Filter out Streamlit's bare-mode ScriptRunContext notice."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not ('missing ScriptRunContext' in message
                    or 'No runtime found' in message)


for _bare_mode_logger in ('streamlit.runtime.scriptrunner_utils.script_run_context',
                          'streamlit.runtime.caching.cache_data_api'):
    logging.getLogger(_bare_mode_logger).addFilter(_DropBareModeScriptRunContext())


# --------------------------------------------------------------------------- #
# Synthetic time-dependent graphs
#
# `_d_Tracce/weighted_tdep.py` needs nothing but a MultiDiGraph whose edges
# carry equal-length weight vectors, so the routing core can be exercised
# without a namelist, a graph product, or any file on disk. These builders are
# shared by test_dijkstra_tdep.py, test_track_metrics.py and test_path_info.py.
# --------------------------------------------------------------------------- #

import networkx as _nx
import numpy as _np
import pytest as _pytest


def _build_tdep_graph(edge_attrs):
    """Build a MultiDiGraph from {(tail, head): {attr: sequence}}.

    Every value is stored as a float ndarray, mirroring what
    `_c_Pesi/makeWeightedGraph.make_nx_graph` puts on a production edge
    (`time=sh_delay[row]`, `CO2t=sh_CO2[row]`). Nodes get `use=-1`, the
    unvisited marker `_dijkstra_tdep` overwrites with 1.
    """
    graph = _nx.MultiDiGraph()
    for (tail, head), attrs in edge_attrs.items():
        graph.add_edge(tail, head,
                       **{name: _np.asarray(values, dtype=float)
                          for name, values in attrs.items()})
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1
    return graph


@_pytest.fixture
def tdep_graph():
    """Factory: {(tail, head): {attr: sequence}} -> MultiDiGraph."""
    return _build_tdep_graph


@_pytest.fixture
def diamond_graph():
    """Factory for the canonical 0 -> {1, 2} -> 3 diamond.

    `upper` is 0-1-3, `lower` is 0-2-3. Each argument is a mapping of edge
    attribute name to a per-timestep sequence, so a test can make the optimal
    branch depend on which time slice the solver picks.
    """
    def _make(edge_0_1, edge_1_3, edge_0_2, edge_2_3):
        return _build_tdep_graph({
            (0, 1): edge_0_1,
            (1, 3): edge_1_3,
            (0, 2): edge_0_2,
            (2, 3): edge_2_3,
        })
    return _make


# --------------------------------------------------------------------------- #
# A repository root built from tracked content only
#
# `.gitignore` excludes `__data`, `__namelist*` and `__product*`, so a fresh
# clone has no job namelist, no bathymetry or forcing netCDF and no product
# tree. `Validazioni/synthetic_namelists.py` assembles one out of the tracked
# templates, the tracked `Navi/` namelists and the tracked fixtures under
# `Validazioni/fixtures/namelists/`.
#
# `pathDefinition._resolve_repo_root` calls `os.getcwd()` on EVERY `get_path`,
# so a single chdir redirects `read_namelist` and `prompt_jobNames` at once.
#
# Deliberately NOT autouse: the other test modules are already hermetic and a
# global chdir would change what they see. A module opts in with
#     pytestmark = pytest.mark.usefixtures('in_fixture_repo')
# --------------------------------------------------------------------------- #

@_pytest.fixture(scope='session')
def fixture_repo_root(tmp_path_factory):
    """The throw-away root, built once per session."""
    from Validazioni.synthetic_namelists import build_namelist_tree

    root = tmp_path_factory.mktemp('visir_repo')
    build_namelist_tree(root)
    return root


@_pytest.fixture
def in_fixture_repo(fixture_repo_root, monkeypatch):
    """Run the test with `fixture_repo_root` as the repository root.

    One chdir is enough: nothing caches the root across a call, because
    `pathDefinition._resolve_repo_root` reads `os.getcwd()` on every
    `get_path`. A future helper that DOES cache -- an `lru_cache` over the
    source tree, say -- has to be invalidated here, on the way in and on the
    way out both.
    """
    monkeypatch.chdir(fixture_repo_root)
    yield fixture_repo_root
