## 10. Validation {#9-validation}

This module handles both unit and integration testing. Software integrity is evaluated through hundreds of unit and functional tests across model operators. Integration testing compares model output against analytical shortest-path solutions in idealized environmental conditions (e.g., "cycloid" and "techy") as well as intercomparison benchmarks, including an MIT partial differential equation solver [5] and OpenCPN (<https://opencpn.org/>).

`pytest` is the canonical entry point for validations.

> ⚠ **Runtime.** Plain `pytest` triggers the full Validazioni pipeline: **816 passed in about 17 minutes** on a recent laptop, and longer on the first run, when the Zenodo archives still have to be downloaded. For day-to-day iteration use `pytest -m "not integration and not slow"` — **794 passed, 22 deselected, ~1 minute**. On Windows one further case is skipped, because peak-RAM profiling relies on the Unix-only `resource` module.

    # FAST: unit tests only (794 passed, ~1 minute, no network, no data).
    # Use this for day-to-day iteration.
    pytest -m "not integration and not slow"

    # As above, plus the production-scale routing graphs (799 passed, ~1 minute).
    pytest -m "not integration"

    # FULL: unit tests + every short-run benchmark job (816 passed, ~17 minutes).
    # Zenodo archives are downloaded on demand (cached under zenodo_download/)
    # and namelists are cleaned up at session end.
    pytest

    # Only the Validazioni benchmark jobs (17 passed, ~20 minutes)
    pytest -m integration

    # Subset by name — e.g. only the VISIR2 Alboran benchmark
    pytest -k Alboran

    # Single file, verbose
    pytest Validazioni/test_angular_utils.py -v


To get the detailed logger trace for a specific run, opt in on the command line:

    pytest -m integration --log-cli-level=INFO

The original interactive runner is still available and fully supported:

    python Validazioni/MAIN_Validazioni.py --job val   # non-interactive
    python Validazioni/MAIN_Validazioni.py             # interactive job picker

It ends with a per-comparison verdict table, an `N passed / M failed` count, and the aggregated
`warn_once` counters (swallowed `MAIN_*` failures, namelist keys the template does not declare).
If any benchmark did not pass it exits non-zero, so it is usable as a CI gate.

A benchmark case counts as passed only when the comparison against its reference actually ran and
matched: a stage that produced no output, or a route whose duration is not a finite number, is
reported as a failure.

Benchmark input data is downloaded on demand from the VISIR-2 Zenodo community and cached under
`zenodo_download/`.
