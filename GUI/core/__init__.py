"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

The logic the VISIR-2 GUI is built on.

The Streamlit front end lives in here too, as `HarbourSelection.py` over its
`utils.py` helpers, but `style` and `basemap` are not part of it: both are
deliberately Streamlit-free and import nothing else from this package, so
they stay unit-testable on their own (`Validazioni/test_gui_basemap.py`) and
are reusable by whatever front end comes next.

Deliberately free of imports: `import GUI.core` must stay cheap, so every
submodule is imported explicitly by the caller that needs it.
"""
