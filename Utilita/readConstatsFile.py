"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import yaml
from Utilita.pathDefinition import get_path


def readConstants():
    with open(get_path('data') + 'constants.yaml', encoding='utf-8') as file:
        constants = yaml.load(file, Loader=yaml.FullLoader)
    return constants


def read_const_speed():
    """Speed prescribed for the vessel, in knots. Always 0.

    Old code:
    const = readConstants()
    return const['numerics'].get('const_speed', 0)

    VISIR-2 ships in speed-loss mode only: the vessel response models are
    evaluated at a fixed engine load and the speed through water follows from
    the environmental forcing. The constant-speed alternative, in which the
    speed is prescribed and the engine load is back-solved from it, was
    withdrawn for the v7 release together with its `numerics.const_speed` key
    in `__data/constants.yaml`.

    A return value of 0 means "no prescribed speed", which every caller
    already handled, so the `const_speed > 0` branches downstream are simply
    never taken. This function is the single seam where the sea-margin mode
    will re-enter when it is added back.
    """
    return 0
