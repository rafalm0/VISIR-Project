"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _b_Campi.readEnvFields._daily_env_paths.

Visualizzazioni asks concat_envFiles for a +1-day buffer beyond the end of the
voyage (netCDF_generator.get_extremes -> ceil(nHours/24) + 1), so the last day
requested is routinely absent from an archive that only holds the days the
pipeline was run on. getCrtFile / getWaveFile / getWindFile raise on a miss,
which used to abort the whole map plot for that folder. The helper must instead
keep the contiguous run that does exist and warn once -- while still failing
loudly when the very first day is missing.

No netCDF is touched: the three getters only do os.listdir + str.startswith,
so empty files with the right names are enough.
"""
import datetime
import logging

import pytest

from Utilita.console_logger import get_warning_counts, reset_warning_counts
from _b_Campi.readEnvFields import _daily_env_paths, infer_files_per_day

START = datetime.datetime(2022, 8, 24)

# The real Aegean archive under __data/envFields/<field>/20220801/
CURRENT_NAMES = '{day}00_h--CURR-b{day}_fc00-sv07.00.nc'
WIND_NAMES = '{day}-ECMWF---AM0100-MEDATL-b{day}_an-fv11.00.nc'
WIND_ALT_NAMES = '{day}-WIND-MEDATL-b{day}-sv07.00.nc'
WAVE_NAMES = '{day}-WAVE-MEDWAM3-MEDATL-b{day}-sv07.00.nc'


@pytest.fixture(autouse=True)
def _isolate_warning_counter():
    reset_warning_counts()
    yield
    reset_warning_counts()


def _archive(tmp_path, pattern, days):
    """Create empty files named like the operational feed, one per day offset."""
    folder = tmp_path / 'envFields'
    folder.mkdir(exist_ok=True)
    for offset in days:
        day = (START + datetime.timedelta(days=offset)).strftime('%Y%m%d')
        (folder / pattern.format(day=day)).touch()
    return str(folder)


def test_short_archive_is_truncated_not_fatal(tmp_path):
    """The reported bug: 3 days on disk, 4 requested -> 3 paths + one warning."""
    folder = _archive(tmp_path, CURRENT_NAMES, [0, 1, 2])

    paths, b_date = _daily_env_paths('current', START, folder, 4)

    assert len(paths) == 3
    assert [p.split('/')[-1][:8] for p in paths] == ['20220824', '20220825', '20220826']
    assert b_date == '2022082600'
    assert get_warning_counts().get('envFields_missing_day_current') == 1


def test_warning_names_the_missing_day_not_the_route_start(tmp_path, caplog):
    folder = _archive(tmp_path, CURRENT_NAMES, [0, 1, 2])

    with caplog.at_level(logging.WARNING, logger='visir'):
        _daily_env_paths('current', START, folder, 4)

    msg = '\n'.join(r.getMessage() for r in caplog.records)
    assert '20220827' in msg          # the buffer day that is absent
    assert 'using the 3 day(s)' in msg


def test_complete_archive_warns_nothing(tmp_path):
    folder = _archive(tmp_path, CURRENT_NAMES, [0, 1, 2])

    paths, _ = _daily_env_paths('current', START, folder, 2)

    assert len(paths) == 2
    assert get_warning_counts() == {}


def test_gap_stops_at_the_contiguous_run(tmp_path):
    """A hole in the middle truncates: concatenating across it would splice
    non-contiguous timestamps and be silently interpolated over."""
    folder = _archive(tmp_path, CURRENT_NAMES, [0, 1, 3])

    paths, _ = _daily_env_paths('current', START, folder, 4)

    assert len(paths) == 2
    assert get_warning_counts().get('envFields_missing_day_current') == 1


def test_missing_first_day_still_raises(tmp_path):
    """Nothing to plot -> the original loud failure must survive."""
    folder = _archive(tmp_path, CURRENT_NAMES, [1, 2])

    with pytest.raises(Exception, match='No current file found for startTime = 20220824'):
        _daily_env_paths('current', START, folder, 4)

    assert get_warning_counts() == {}


@pytest.mark.parametrize('field, pattern', [
    ('wind', WIND_NAMES),
    ('wind', WIND_ALT_NAMES),   # the '-WIND-' fallback naming
    ('wave', WAVE_NAMES),
])
def test_dispatch_covers_wind_and_wave(tmp_path, field, pattern):
    folder = _archive(tmp_path, pattern, [0, 1, 2])

    paths, _ = _daily_env_paths(field, START, folder, 4)

    assert len(paths) == 3
    assert get_warning_counts().get(f'envFields_missing_day_{field}') == 1


@pytest.mark.parametrize('field, pattern, err', [
    ('wind', WIND_NAMES, 'No wind file found'),
    ('wave', WAVE_NAMES, 'No wave file found'),
])
def test_every_field_still_raises_on_a_missing_first_day(tmp_path, field, pattern, err):
    folder = _archive(tmp_path, pattern, [1, 2])

    with pytest.raises(Exception, match=err):
        _daily_env_paths(field, START, folder, 4)


# --------------------------------------------------------------------------- #
# forcing_frequency, inferred rather than declared
# --------------------------------------------------------------------------- #

def _axis(hours, step=1):
    """An hourly time axis `hours` long, as `get_netCDF_timestamps` returns."""
    return [START + datetime.timedelta(hours=h) for h in range(0, hours, step)]


@pytest.mark.parametrize('hours, expected', [
    (24, 1.0),        # 00:00..23:00 -> one day, one file per day
    (2, 1.0),         # a two-hour file still stands for its one day
    (72, 1 / 3),      # three days in one file
    (120, 1 / 5),     # the `nFilesPerDay: 1/5` of the alboran benchmark
])
def test_files_per_day_comes_off_the_time_axis(hours, expected):
    """`forcing_frequency` used to be hand-written for a user-supplied netCDF,
    and could only ever be a guess. One file spanning N days is 1/N per day."""
    assert infer_files_per_day(_axis(hours)) == pytest.approx(expected)


@pytest.mark.parametrize('axis', [None, [], [START]])
def test_a_time_axis_too_short_to_span_anything_reads_as_one_file_a_day(axis):
    """The value divides nothing in the user-file branch, so the fallback only
    has to be finite and non-zero -- which is exactly what the old
    `day / forcing_frequency` could not promise."""
    assert infer_files_per_day(axis) == 1.0
