"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import importlib.util
import os
import subprocess
import sys

# Modules the Streamlit app actually imports (GUI/core/HarbourSelection.py and
# GUI/core/utils.py). cartopy is NOT among them: checking it could never catch a
# missing GUI dependency.
REQUIRED_MODULES = ('streamlit', 'plotly', 'streamlit_plotly_events')


if __name__ == "__main__":
    # The app is a package module now: GUI/core/HarbourSelection.py reaches its
    # helpers as `GUI.core.utils`, which in turn imports Utilita.pathDefinition,
    # so the repo root must be on PYTHONPATH for the streamlit child process.
    # The app path itself comes from __file__, since PYTHONPATH may legitimately
    # hold several entries.
    if os.getenv('PYTHONPATH') is None:
        print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
        exit(-1)

    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        print(f'[ERROR] missing module(s): {", ".join(missing)}. Check that visir-venv is set as '
              f'your virtual environment and up to date (conda env update -f visir-venv.yaml).')
        exit(-1)

    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'core', 'HarbourSelection.py')
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # `cwd=repo_root`: `Utilita.pathDefinition._resolve_repo_root` reads
    # `os.getcwd()` on every `get_path` call, and the offline coastline the map
    # now draws is resolved through it as `__data/shoreline/...`. Started from
    # anywhere else, the harbour map loses its land.
    print('[INFO] Starting the streamlit app...')
    process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", app_path],
                               cwd=repo_root)

    try:
        process.wait()  # prevent the code to terminate (pycharm workaround)
    except KeyboardInterrupt:
        process.terminate()
        process.wait()
