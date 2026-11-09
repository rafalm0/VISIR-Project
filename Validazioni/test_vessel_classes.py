"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for Navi/VesselClasses.

Covers:
  - `VesselClass.angle_to_0180`  — symmetric remap of heading angle to [0, 180]
  - `VesselClass.check_eval_type` — guard for unsupported eval types
  - `VesselClass.get_model`       — error path on empty models_dict
  - Smoke-import test for every concrete vessel class in the package

The `ship_id` passed below is incidental: `VesselClass.__init__` only forwards it
to `LUTScaler`, which does not branch on it. Any shipped vessel name will do.
"""
import importlib
import pkgutil

import numpy as np
import pytest

import Navi.VesselClasses
from Navi.VesselClasses.VesselClass import VesselClass


# --------------------------------------------------------------------------- #
# VesselClass.angle_to_0180
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    'psi_in, expected',
    [
        (0.0, 0.0),
        (90.0, 90.0),
        (180.0, 180.0),
        (200.0, 160.0),      # symmetric reflection across 180
        (360.0, 0.0),
        (-30.0, 30.0),       # negative wrap-around
        (-180.0, 180.0),
    ],
)
def test_angle_to_0180_scalar(psi_in, expected):
    v = VesselClass('unizd_Ferry', psi_in, ['n'])
    assert np.isclose(v.psi, expected, atol=1e-9)


def test_angle_to_0180_array():
    psi = np.array([0.0, 90.0, 200.0, -30.0])
    v = VesselClass('unizd_Ferry', psi, ['n'])
    assert np.allclose(v.psi, [0.0, 90.0, 160.0, 30.0], atol=1e-9)


def test_angle_to_0180_skipped_when_remap_disabled():
    # remap_to_0180=0 must preserve the input
    psi = np.array([200.0, -30.0])
    v = VesselClass('unizd_Ferry', psi, ['n'], remap_to_0180=0)
    assert np.allclose(v.psi, [200.0, -30.0], atol=1e-9)


# --------------------------------------------------------------------------- #
# VesselClass.check_eval_type
# --------------------------------------------------------------------------- #

def test_check_eval_type_passes_for_known():
    v = VesselClass('unizd_Ferry', 0.0, ['n', 's', 'r'])
    # Returns None, does not raise
    assert v.check_eval_type('n') is None
    assert v.check_eval_type('s') is None
    assert v.check_eval_type('r') is None


def test_check_eval_type_raises_for_unknown():
    v = VesselClass('unizd_Ferry', 0.0, ['n', 's'])
    with pytest.raises(Exception, match='EvalType'):
        v.check_eval_type('zz')


# --------------------------------------------------------------------------- #
# VesselClass.get_model
# --------------------------------------------------------------------------- #

def test_get_model_raises_when_models_dict_empty():
    # Base VesselClass does not populate models_dict; concrete subclasses do.
    v = VesselClass('unizd_Ferry', 0.0, ['n'])
    with pytest.raises(Exception, match='Unavailabe eval_type'):
        v.get_model(True, 'n')


# --------------------------------------------------------------------------- #
# Smoke-import: every vessel class module must load
# --------------------------------------------------------------------------- #

VESSEL_MODULES = sorted(
    m.name for m in pkgutil.iter_modules(Navi.VesselClasses.__path__)
)


@pytest.mark.parametrize('module_name', VESSEL_MODULES)
def test_vessel_module_imports(module_name):
    """Each concrete vessel class module must import cleanly."""
    importlib.import_module(f'Navi.VesselClasses.{module_name}')
