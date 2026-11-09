"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Typed exceptions for VISIR-2.

Per IMPLEMENTATION_PLAN_HARDENING.md §1.1, the model has historically
swallowed every failure mode via bare `except:` clauses. This module
gives callers a small, fixed taxonomy they can catch when they actually
want to.

Anything new in the codebase that raises should pick one of these
(or subclass `VisirError`). Bare `Exception` is still tolerated where
the surrounding code only needs to log-and-continue.
"""


class VisirError(Exception):
    """Base class for every VISIR-2 specific failure."""


class ForcingHorizonExceeded(VisirError):
    """Cumulative travel time exceeded the available forcing horizon.

    Raised (or warn_once-logged) by the time-dependent Dijkstra when
    the persistence-hypothesis cap kicks in.
    """


class EdgeWeightMissing(VisirError):
    """An edge in the routing graph has a missing/NaN weight at the queried
    time index. Currently only logged via warn_once; reserved for callers
    that want to convert it into a hard failure."""


class VesselModelLoadError(VisirError):
    """A vessel performance model file (NN, B-spline, OLS, scaler) could not
    be loaded. Distinguishes "file missing" from "file present but corrupt"."""


class SolverNonConvergence(VisirError):
    """A scipy.optimize root/minimize call failed to converge for a single
    (edge, timestep) cell. Currently logged and NaN-filled; reserved for
    callers that want strict mode."""


class NamelistParseError(VisirError):
    """A namelist YAML was found but failed to parse, or violated a required
    schema constraint. Distinct from `NamelistNotFoundError`, which means the
    user pointed at the wrong path."""


class NamelistNotFoundError(VisirError, FileNotFoundError):
    """A namelist YAML (or a module template) is not on disk.

    Subclasses `FileNotFoundError` so every existing handler keeps working —
    `Validazioni/MAIN_Validazioni.py` catches it by that name and reads
    `.filename`, and the broad `except Exception` arms deep in the pipeline
    are unaffected.

    `__str__` is overridden on purpose. `OSError.__str__` reformats itself as
    ``[Errno {errno}] {strerror}: {filename}`` the moment `.filename` is set,
    which silently threw away the carefully-built message: a missing namelist
    used to print ``[Errno None] None: '/.../aaaaa.yaml'`` while the real text
    survived only in `args[0]`.
    """

    def __init__(self, message, filename=None, module=None, job_name=None,
                 suggestion=None):
        super().__init__(message)
        self.filename = filename
        self.module = module
        self.job_name = job_name
        self.suggestion = suggestion

    def __str__(self):
        return self.args[0] if self.args else super().__str__()


class BenchmarkNotPassed(VisirError):
    """One or more Validazioni benchmarks did not reproduce their reference
    values within tolerance, or never produced a verdict at all (the
    comparison was skipped because the route computation failed upstream).
    Raised by the Validazioni entry point so a benchmark regression is a
    non-zero exit rather than a 'DONE' banner."""
