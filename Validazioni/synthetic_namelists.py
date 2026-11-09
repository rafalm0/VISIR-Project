"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Assemble a throw-away VISIR-2 repository root out of GIT-TRACKED content only.

Not a test module -- the helper behind `conftest.py`'s `in_fixture_repo`, so a
test that opts into it never reads the developer's `__namelist/`, `__data/` or
`__product/`.

**Why this exists.** `.gitignore` excludes `__data`, `__namelist*` and
`__product*` wholesale; only the six `template_*.yaml`, the eleven
`__namelist/Navi/` files and a handful of `__data/` CSVs are force-added. A
fresh clone therefore has no job namelist, no bathymetry or forcing netCDF and
no product tree at all -- yet five test modules used to sweep
`__namelist/*/*.yaml` and read `_a_Grafi/Tyrrhenian.yaml` by name. Worse,
`_a_Grafi/SicilyCanal.yaml`, `_a_Grafi/Alboran.yaml` and `_c_Pesi/MIT_test.yaml`
are unpacked from the Zenodo benchmark archives and **deleted again on
teardown**, so those tests only ever passed in the window after an integration
run. The verdict depended on what happened to be lying on the disk.

**How the redirection works.** `Utilita/pathDefinition.py:_resolve_repo_root`
is `os.getcwd()` when it holds `__data/`, else its parent, and it is recomputed
on every `get_path` call. One `monkeypatch.chdir(root)` therefore redirects
`read_namelist` and `Utilita/utils.py:prompt_jobNames` at once.

**`Navi/` is a symlink, not a copy.** `get_path('navi_models')` resolves
against the root, so anything that reads the vessel MODELS -- as opposed to the
`__namelist/Navi/` namelists, which are copied in -- reaches the SOURCE tree
through the link. Nothing in the suite depends on it today; it is here so the
throw-away root has the shape of a real checkout.

The two netCDFs are synthesized rather than copied, because the real ones are
hundreds of megabytes of download. Their extents are not decoration:
`test_grafi_asks_for_strict_containment_at_the_call_site` rewrites a graph's
`latMin` to EMODnet's exact southern edge, `33.7484375`, and asserts the strict
comparison reports `'south'`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

__all__ = ['build_namelist_tree', 'fixture_namelists', 'fixture_jobs', 'FIXTURES',
           'BATHYMETRY_FILE', 'BATHYMETRY_BBOX', 'WAVE_FILE', 'GRAPH_PRODUCT',
           'TRACCE_PRODUCTS']

#: `Validazioni/fixtures/namelists/` -- the tracked job namelists the sweeps run
#: over, in place of whatever the developer has under `__namelist/`.
FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'namelists'

_REPO_ROOT = Path(__file__).resolve().parent.parent

#: Copied verbatim from the checkout because they ARE tracked, so a fresh clone
#: has them and a test may legitimately depend on their exact text.
_TRACKED_DATA = ('constants.yaml', os.path.join('harbours', 'harbours_DB.csv'))

#: EMODnet's real footprint, which three tests in
#: `test_gui_namelist_validation.py` are calibrated against.
BATHYMETRY_FILE = 'MED_BS_EMODNET2020_s27.4n48.5w-9.e45.nc'
BATHYMETRY_BBOX = {'lat_min': 33.7484375, 'lat_max': 48.5,
                   'lon_min': -9.0, 'lon_max': 45.0}
#: Every `bathymetry.var_name` a fixture names, so the file really has it.
_BATHYMETRY_VARS = ('elevation', 'depth')

#: `_b_Campi/tyrr_wa_5d_fc.yaml` asks `n_days: 10` of this five-day forecast.
WAVE_FILE = 'tyrr_wave_5d_fc.nc'
_WAVE_EPOCH = 'hours since 2026-10-01 00:00:00'
_WAVE_STEPS = 120

#: `_a_Grafi/Tyrrhenian.yaml` is nu=4, invDx=12, maxDraught=6, so this is the
#: directory it will write -- and its existence is what turns the productName
#: finding from INFO into the overwrite WARNING.
GRAPH_PRODUCT = 'Tyrrhenian_nu04_inv012_T06'

#: The `inputFolder` values the Visualizzazioni fixture and the `_ERRORS` table
#: name. Both spellings are needed: the bare graph directory and the full
#: five-level run path.
TRACCE_PRODUCTS = (
    'Aegean_nu05_inv015_T06',
    os.path.join('Aegean_nu05_inv015_T06', 'Aegean__SP_rev',
                 'unige_First_367__P000__Fcu-wi', 'GRMON_TRMRM', '20220824_0300'),
)


def fixture_namelists(include_tracked: bool = True) -> list[str]:
    """Every namelist a sweep may read, as absolute paths, sorted.

    The fixture job namelists plus -- when `include_tracked` -- the six
    `template_*.yaml` and the eleven `__namelist/Navi/` files, which are
    force-added to git and therefore present on any checkout.
    """
    out = [str(path) for path in sorted(FIXTURES.glob('*/*.yaml'))]
    if include_tracked:
        namelist = _REPO_ROOT / '__namelist'
        out += [str(path) for path in sorted(namelist.glob('*/template_*.yaml'))]
        out += [str(path) for path in sorted(namelist.glob('Navi/*.yaml'))
                if not path.name.startswith('template_')]
        out += [str(path) for path in sorted(namelist.glob('Navi/legacy/*.yaml'))]
    return sorted(out)


def fixture_jobs(module_dir: str) -> list[str]:
    """Job names under one fixture module directory, template-free by construction."""
    return sorted(path.stem for path in (FIXTURES / module_dir).glob('*.yaml'))


def _write_bathymetry(path: Path) -> None:
    """A header-only netCDF with EMODnet's exact extent.

    A bbox reader matches the axes by SUBSTRING on the variable name and
    reads only the first and last element, so two-point vectors carry the whole
    contract -- no need to write a real grid.
    """
    import netCDF4
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, 'w') as dataset:
        dataset.createDimension('lat', 2)
        dataset.createDimension('lon', 2)
        lat = dataset.createVariable('lat', 'f8', ('lat',))
        lat[:] = np.array([BATHYMETRY_BBOX['lat_min'], BATHYMETRY_BBOX['lat_max']])
        lon = dataset.createVariable('lon', 'f8', ('lon',))
        lon[:] = np.array([BATHYMETRY_BBOX['lon_min'], BATHYMETRY_BBOX['lon_max']])
        for name in _BATHYMETRY_VARS:
            dataset.createVariable(name, 'f4', ('lat', 'lon'))[:] = np.zeros((2, 2), 'f4')


def _write_wave(path: Path) -> None:
    """A five-day hourly forcing. The axis is found by its `units`, not its name."""
    import netCDF4
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, 'w') as dataset:
        dataset.createDimension('time', _WAVE_STEPS)
        dataset.createDimension('lat', 2)
        dataset.createDimension('lon', 2)
        axis = dataset.createVariable('time', 'f8', ('time',))
        axis.units = _WAVE_EPOCH
        axis[:] = np.arange(_WAVE_STEPS, dtype='f8')
        dataset.createVariable('lat', 'f8', ('lat',))[:] = np.array([36.0, 45.0])
        dataset.createVariable('lon', 'f8', ('lon',))[:] = np.array([2.0, 16.0])
        for name in ('VHM0', 'VMDR'):
            dataset.createVariable(name, 'f4', ('time', 'lat', 'lon'))[:] = \
                np.zeros((_WAVE_STEPS, 2, 2), 'f4')


def build_namelist_tree(root) -> dict:
    """Populate `root` as a VISIR-2 repository root and return the paths built.

    Everything placed here comes from git: the tracked templates and `Navi/`
    namelists, the tracked `__data/` CSVs, the fixture job namelists, and two
    synthesized netCDFs. Nothing is read from the developer's `__namelist/`,
    `__data/` or `__product/`.
    """
    root = Path(root)
    data = root / '__data'
    namelist = root / '__namelist'

    for relative in _TRACKED_DATA:
        target = data / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(_REPO_ROOT / '__data' / relative, target)

    _write_bathymetry(data / 'bathymetry' / BATHYMETRY_FILE)
    _write_wave(data / 'envFields' / 'wave' / WAVE_FILE)
    for field in ('current', 'wind'):
        (data / 'envFields' / field).mkdir(parents=True, exist_ok=True)

    for template in sorted((_REPO_ROOT / '__namelist').glob('*/template_*.yaml')):
        target = namelist / template.parent.name / template.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(template, target)

    for vessel in sorted((_REPO_ROOT / '__namelist' / 'Navi').rglob('*.yaml')):
        target = namelist / vessel.relative_to(_REPO_ROOT / '__namelist')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(vessel, target)

    for job in sorted(FIXTURES.glob('*/*.yaml')):
        target = namelist / job.parent.name / job.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(job, target)

    (root / '__product' / '_a_Grafi' / GRAPH_PRODUCT).mkdir(parents=True, exist_ok=True)
    for relative in TRACCE_PRODUCTS:
        (root / '__product' / '_d_Tracce' / relative).mkdir(parents=True, exist_ok=True)
    # `_check_visualizzazioni` downgrades to a WARNING only once the directory
    # holds a run, so give the leaf one.
    leaf = root / '__product' / '_d_Tracce' / TRACCE_PRODUCTS[-1]
    (leaf / 'Solutions.csv').write_text('Name\n', encoding='utf-8')

    # `get_path('navi_models')` must reach the SOURCE tree, not `__namelist/`.
    link = root / 'Navi'
    if not link.exists():
        try:
            link.symlink_to(_REPO_ROOT / 'Navi', target_is_directory=True)
        except OSError:                          # filesystems without symlinks
            shutil.copytree(_REPO_ROOT / 'Navi', link,
                            ignore=shutil.ignore_patterns('__pycache__'))

    return {'root': str(root),
            'namelist': str(namelist),
            'data': str(data),
            'product': str(root / '__product'),
            'bathymetry': str(data / 'bathymetry' / BATHYMETRY_FILE),
            'wave': str(data / 'envFields' / 'wave' / WAVE_FILE)}
