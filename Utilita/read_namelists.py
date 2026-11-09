"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import datetime
import difflib
import glob
import re
import traceback

import yaml
import munch
import numpy as np

from Utilita.console_logger import myprint, eprint, warn_once
from Utilita.exceptions import NamelistNotFoundError, NamelistParseError
from Utilita.pathDefinition import get_path
import pandas as pd
import os
import numpy as np


# Continuation lines of a namelist error line up under the `eprint` prefix
# ("HH:MM:SS [ERROR]\t"), so the message reads as one block in the console.
_MSG_INDENT = ' ' * 11

# Repo root, used to print `__namelist/_a_Grafi/x.yaml` instead of the full
# (very long) absolute path.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The single timestamp spelling every module template documents:
#: `YYYY-MM-DDThh:mm:ssZ`. Also the format `_c_Pesi/MAIN_Pesi.py`,
#: `_c_Pesi/readEdgeWeight.py` and `_d_Tracce/voyageplan.py` each re-declare.
ISO8601_FMT = '%Y-%m-%dT%H:%M:%SZ'
_ISO8601_RE = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$')

#: Date-valued namelist key of each module, and whether it is mandatory.
#: `Campi.startTime` is genuinely optional (it only crops the forcing); an
#: absent `Pesi.ATD` / `Tracce.departureDateTime` used to inherit `''` from the
#: template and die later inside strptime with a raw ValueError.
_DATE_KEYS = {'Campi': ('startTime', False),
              'Pesi': ('ATD', True),
              'Tracce': ('departureDateTime', True)}


def _short_path(path):
    """Path relative to the repo root when it lives there, else unchanged."""
    abs_path = os.path.abspath(path)
    if abs_path.startswith(_REPO_ROOT + os.sep):
        return os.path.relpath(abs_path, _REPO_ROOT)
    return path


#: Sub-directory of a module's namelist folder holding entries that still LOAD
#: by name but are no longer offered as a choice. Today only `__namelist/Navi/`
#: has one: the three VISIR1 look-up-table vessels reproduce the VISIR-1
#: benchmarks and `Cycloid` / `Techy_example_3` / `wind_analytic` are analytic
#: benchmark pseudo-vessels, so none of the six is meant for ordinary routing.
LEGACY_DIR = 'legacy'

#: Hull / operational condition defaults, the value `vessel_condition` resolves
#: to now that no shipped vessel model reads it. Floats, because that is what a
#: future hull-condition model will want back (see `get_vessel_suff`).
_HULL_DEFAULTS = {'draft': 0.0, 'trim': 0.0, 'days_since_cleaning': 0.0}

#: Keys WITHDRAWN from the module templates but still read by the pipeline.
#:
#: The template is the surface a user reads to learn what is configurable, and
#: none of these belongs on it: `anlt_flag` switches onto the analytic benchmark
#: code path, `forcing_frequency` describes the operational daily feed only, and
#: `vessel_condition` is a hook for a hull-condition model that no shipped vessel
#: implements. Dropping the lines alone would be a silent behaviour change --
#: `namelist_postProc` reads all three unguarded -- so the value the pipeline
#: uses when the key is absent is DECLARED here instead.
#:
#: A namelist that still carries one keeps working and its value wins; see
#: `_apply_deprecated_defaults`.
DEPRECATED_KEYS = {
    'Campi': {'anlt_flag': 0,
              'forcing_frequency': {'current': 1, 'wave': 1, 'wind': 1}},
    'Pesi': {'anlt_flag': 0, 'vessel_condition': _HULL_DEFAULTS},
    'Tracce': {'anlt_flag': 0, 'vessel_condition': _HULL_DEFAULTS},
    # `title` stamped one caption on every figure of a run and `filters`
    # narrowed the scatter plot to a subset of the solutions -- withdrawn
    # because no shipped job namelist has ever set either. The values below are
    # what the blank template entries resolved to (`yaml.BaseLoader` reads an
    # empty scalar as ''), so the unguarded `len(namelist.title)` in
    # `_e_Visualizzazioni/MAIN_Visualizzazioni.py` and `len(filters.chi_values)`
    # in `selectTracks.py:filterSolutions` keep working untouched.
    'Visualizzazioni': {'title': '',
                        'filters': {'optimPars': '', 'chi_values': ''}},
}


def _iso8601_problem(value):
    """Shortest accurate reason `value` is not `YYYY-MM-DDThh:mm:ssZ`, else None."""
    if _ISO8601_RE.match(value):
        try:
            datetime.datetime.strptime(value, ISO8601_FMT)
            return None
        except ValueError as e:
            # strptime only phrases the out-of-range DAY usefully; every other
            # case just echoes the format string, which `expected:` already shows.
            reason = str(e)
            return reason if not reason.startswith('time data') else (
                'not a real date/time (month 01-12, day 01-31, '
                'hour 00-23, minute/second 00-59)')
    if value != value.strip():
        return 'leading/trailing whitespace'
    if _ISO8601_RE.match(value.upper()):
        return "'T' and 'Z' must be upper case"
    if 'T' not in value:
        return "use 'T' between the date and the time"
    date_part, _, time_part = value.partition('T')
    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_part):
        return 'date part must be YYYY-MM-DD'
    if not time_part.endswith('Z'):
        return ("unexpected characters after the trailing 'Z'"
                if 'Z' in time_part else "missing trailing 'Z' (UTC)")
    if not re.match(r'^\d{2}:\d{2}:\d{2}Z$', time_part):
        return 'time part must be hh:mm:ssZ'
    return 'expected exactly YYYY-MM-DDThh:mm:ssZ'


def check_ISO8601(value, key, required=True):
    """Validate one namelist date, or raise `NamelistParseError`.

    VISIR-2 documents a single timestamp spelling on every module template --
    `YYYY-MM-DDThh:mm:ssZ` -- but six mutually inconsistent parsers consume it
    downstream (`_b_Campi/readEnvFields.py` slices `[:10]`, `_c_Pesi` uses a
    strict `strptime`, `_d_Tracce` a permissive `fromisoformat`, `str2datetime`
    strips separators and slices by position). A malformed value therefore
    failed differently in each module, and some spellings -- `2022-0109T…Z`,
    `2022-01-09T00:00:00Zs` -- ran to completion on a silently wrong date.
    This is the one gate: anything not exactly canonical stops the run here.

    `key` is the spelling to name in the message, i.e. what the user actually
    wrote (`ETD` rather than its `departureDateTime` alias).
    """
    if value is None or value == '':
        if not required:
            return value
        raise NamelistParseError(
            f'key {key!r} is required but has no value.\n'
            f'{_MSG_INDENT}expected : YYYY-MM-DDThh:mm:ssZ  (e.g. 2022-01-09T00:00:00Z)')

    if not isinstance(value, str):
        # `_eval` evaluates every scalar, so `20220109` arrives as an int and
        # `2022-1-9` as the int 2012 (a subtraction). Neither is a date.
        raise NamelistParseError(
            f'key {key!r} is not a valid ISO 8601 timestamp.\n'
            f'{_MSG_INDENT}got      : {value!r} (read as {type(value).__name__})\n'
            f'{_MSG_INDENT}expected : YYYY-MM-DDThh:mm:ssZ  (e.g. 2022-01-09T00:00:00Z)\n'
            f'{_MSG_INDENT}problem  : quote the value, or write it in full')

    problem = _iso8601_problem(value)
    if problem is not None:
        raise NamelistParseError(
            f'key {key!r} is not a valid ISO 8601 timestamp.\n'
            f'{_MSG_INDENT}got      : {value!r}\n'
            f'{_MSG_INDENT}expected : YYYY-MM-DDThh:mm:ssZ  (e.g. 2022-01-09T00:00:00Z)\n'
            f'{_MSG_INDENT}problem  : {problem}')

    return value


def _load_yaml_with_helpful_errors(path):
    """Read a YAML file and return its Munch-ified content.

    On parse failure, re-raises as `NamelistParseError` with the file path
    plus the offending line/column from the YAML scanner — replaces the
    historical opaque "Error reading job namelist: ..." (D.5).
    """
    try:
        with open(path, encoding='utf-8') as fp:
            text = fp.read()
    except FileNotFoundError:
        # Bubble up untouched; the caller catches FileNotFoundError
        # separately (A.3) to give it a friendly message instead of a
        # traceback.
        raise
    except OSError as e:
        raise NamelistParseError(
            f'Could not read namelist {path}: {e}'
        ) from e

    try:
        data = yaml.load(text, Loader=yaml.BaseLoader)
    except yaml.YAMLError as e:
        mark = getattr(e, 'problem_mark', None) or getattr(e, 'context_mark', None)
        if mark is not None:
            location = f'{_short_path(path)}:{mark.line + 1}:{mark.column + 1}'
        else:
            location = _short_path(path)
        problem = getattr(e, 'problem', None) or str(e)
        raise NamelistParseError(
            f'YAML parse error in {location} — {problem}'
        ) from e

    return munch.munchify(data)


def read_namelist(file_name, module, logged_namelist=None, skip_postProc=False):
    namelistDir = get_path('namelist')

    module_str = get_module_str(module)

    modules = os.listdir(namelistDir)
    if module_str not in modules:
        if module_str.lower().capitalize() in modules:
            module = module.lower().capitalize()
        else:
            known = ', '.join(sorted(m for m in modules if not m.startswith('.')))
            raise NamelistNotFoundError(
                f'Unknown module {module_str!r}.\n'
                f'{_MSG_INDENT}no such directory under {_short_path(namelistDir)}/\n'
                f'{_MSG_INDENT}known modules: {known}',
                filename=os.path.join(namelistDir, module_str), module=module)

    default = read_default_namelist(os.path.join(namelistDir, module_str), module)
    custom = {}

    if logged_namelist != None:
        """
        Example of usage for logged namelists:
                logged_namelist = munch.munchify(yaml.load(open('.../__product/Pesi/a1_nu04_inv012_T09/unige_Flybridge/70/k1/Fcu-wa_20221001T030000_20221001T040000_30_Sint1_Campi.yaml').read(),
                                        Loader=yaml.BaseLoader))
                namelist = read_namelist(None, 'Campi', logged_namelist=logged_namelist)

        """
        custom = logged_namelist
    else:
        namelist_path, _ = get_namelist_with_extension(namelistDir, module, file_name)
        custom = _load_yaml_with_helpful_errors(namelist_path)

    namelist = {}

    # if 'ETD' in default.keys():
    #     default['departureDateTime'] = default['ETD']
    # Every shipped Tracce namelist writes `ETD`, not the template's
    # `departureDateTime`. Remember which spelling is actually in the file so
    # `check_ISO8601` names a key the user can grep for.
    date_key_written = None
    if 'departureDateTime' not in custom.keys() and 'ETD' in custom.keys():
        custom['departureDateTime'] = custom['ETD']
        date_key_written = 'ETD'

    # The merge used to iterate `default.keys()` only, which silently DROPPED
    # every key the template didn't happen to declare. That made renamed /
    # newer namelist keys vanish without a trace — e.g. the benchmark namelist
    # `_b_Campi/alboran_cw.yaml` supplies `fileNames` + `nFilesPerDay` while
    # `template_Campi.yaml` still declares only the legacy `forcing_fileNames`
    # + `forcing_frequency`, so both were discarded, the legacy aliasing in
    # `namelist_postProc` below could never fire, and Campi silently ran on
    # template defaults (wrong file count, no explicit netCDF path).
    # Now custom-only keys survive, and each one is reported once so a typo
    # is visible instead of being ignored.
    unknown_keys = [key for key in custom.keys() if key not in default]
    deprecated = set(DEPRECATED_KEYS.get(module, {}))
    for key in unknown_keys:
        if key in deprecated:
            # A key the templates withdrew on purpose. `_apply_deprecated_defaults`
            # reports it as deprecated; "check for a typo" would contradict that.
            continue
        # warn_once(f'namelist_unknown_key_{module_str}_{key}',
                #   f'{module_str}/{file_name or "<logged namelist>"}: key {key!r} is not '
                #   f'declared in template_{module}.yaml (kept, but check for a typo)')

    for key in list(default.keys()) + unknown_keys:
        namelist[key] = get_values(custom.get(key), default.get(key), key)

    namelist = munch.munchify(namelist)

    # Validate the module's date AFTER the merge (so a template default is seen)
    # and after `_eval` has had its chance to change the value's type.
    # Skipped for a logged namelist: `_e_Visualizzazioni` re-reads
    # `_namelist_Pesi.yaml`, a yaml.dump of the POST-processed namelist whose
    # `ATD` is already a datetime and therefore dumps as `2023-06-08 18:00:00`.
    if module in _DATE_KEYS and logged_namelist is None:
        key, required = _DATE_KEYS[module]
        check_ISO8601(namelist.get(key), date_key_written or key, required)

    if not skip_postProc:
        namelist = namelist_postProc(namelist, module)

    return namelist

def get_module_str(module):
    module_lower = module.lower()
    module_str_dict = {'grafi':'_a_Grafi', 'campi': '_b_Campi', 'pesi': '_c_Pesi', 'tracce': '_d_Tracce', 'visualizzazioni': '_e_Visualizzazioni', 'analitiche': 'Analitiche', 'validazioni':'Validazioni'}
    return module_str_dict[module_lower] if module_lower in module_str_dict else module

def get_vessel_condition(namelist):
    """Read hull condition params from namelist with safe defaults (0 if missing).

    Tolerates a blank sub-value as well as a missing block: now that
    `vessel_condition` is off the templates there is no default to inherit, and
    `__namelist/_d_Tracce/aaa.yaml` writes the block with every value empty --
    which used to reach here as None and raise on `float(None)`.
    """
    vc = getattr(namelist, 'vessel_condition', None) or {}
    out = {}
    for name in _HULL_DEFAULTS:
        raw = vc.get(name) if hasattr(vc, 'get') else None
        out[name] = float(raw) if raw is not None and raw != '' else 0.0
    return out

def get_vessel_suff(namelist_in):
    # Hull condition suffix for the product folder name. Currently UNUSED: the
    # three call sites (_c_Pesi/saveEdgeWeight.py, _c_Pesi/readEdgeWeight.py,
    # _d_Tracce/MAIN_Tracce.py) are commented out while no vessel model reads
    # draft/trim/days_since_cleaning. Kept as the seam those three uncomment
    # together when a hull-condition model lands -- they must change as one, or
    # Pesi writes a path Tracce cannot find.
    vc = get_vessel_condition(namelist_in)
    vc_parts = []
    for pref, vcf in zip(['D', 'T', 'F'], ['draft', 'trim', 'days_since_cleaning']):
        vc_parts.append(f'{pref}{vc[vcf]}')
    
    return '_'.join(vc_parts) if vc_parts else ''

def namelist_dir_for(module):
    """Absolute, normalised namelist directory of `module`.

    `get_path('namelist')` already ends in a separator while every caller
    appended another one, so paths used to print as `__namelist//_a_Grafi/`.
    """
    return os.path.normpath(os.path.join(get_path('namelist'),
                                         get_module_str(module)))


def list_jobNames(module, namelistDir=None, include_legacy=False):
    """Sorted job names available for `module` (no extension).

    Excludes the module template, dotfiles and SUB-DIRECTORIES. `prompt_jobNames`
    and the "did you mean" hint below share this so the two can never disagree.
    `namelistDir` overrides the parent of the module directory (tests).

    `include_legacy` additionally lists `<module>/legacy/`, the drawer the VISIR1
    and analytic-benchmark vessel namelists were moved into so the interactive
    picker stops offering them. They are still perfectly loadable by name -- see
    `get_namelist_with_extension` -- so anything that VALIDATES a name (rather
    than proposing one) has to ask for them.
    """
    module_str = get_module_str(module)
    if namelistDir is None:
        module_dir = namelist_dir_for(module)
    else:
        module_dir = os.path.normpath(os.path.join(namelistDir, module_str))
    try:
        entries = os.listdir(module_dir)
    except OSError:
        return []

    template_prefix = f'template_{module}.'.lower()
    jobs = []
    for fname in entries:
        if fname.startswith('.'):
            continue
        if fname.lower().startswith(template_prefix):
            continue
        if os.path.isdir(os.path.join(module_dir, fname)):
            # `legacy/` is a drawer, not a job.
            continue
        jobs.append(fname.replace('.yaml', '').replace('.yml', ''))

    if include_legacy:
        for path in glob.glob(os.path.join(module_dir, LEGACY_DIR, '*.y*')):
            jobs.append(os.path.splitext(os.path.basename(path))[0])

    return sorted(jobs)


def _missing_namelist_message(module_dir, module, file_name, expected_path):
    """Build the multi-line "namelist not found" text (see report_namelist_error)."""
    lines = [f'Namelist {file_name!r} not found for module {module}.',
             f'searched : {_short_path(expected_path)} (or .yml)']

    suggestion = None
    if os.path.isdir(module_dir):
        jobs = list_jobNames(module, namelistDir=os.path.dirname(module_dir),
                             include_legacy=True)
        close = difflib.get_close_matches(str(file_name), jobs, n=1, cutoff=0.6)
        if close:
            suggestion = close[0]
            lines.append(f'did you mean: {suggestion}')
        if jobs:
            lines.append('hint: omit --job to list the available jobs.')
        else:
            lines.append(f'no namelists installed in {_short_path(module_dir)}/ '
                         f'(only the module template is present).')
    else:
        lines.append(f'namelist directory does not exist: {_short_path(module_dir)}/')

    return (_MSG_INDENT.join(line + '\n' for line in lines)).rstrip('\n'), suggestion


def get_namelist_with_extension(namelistDir, module, file_name):
    short_fname = str(file_name).replace('.yaml', '').replace('.yml', '')
    module_str = get_module_str(module)
    module_dir = os.path.normpath(os.path.join(namelistDir, module_str))
    # A name still resolves after its file was filed under `legacy/`, so moving
    # the VISIR1 / analytic vessel namelists out of the user's way needed no
    # change at any of the 16 `read_namelist(..., 'Navi')` call sites -- nor to
    # `namelist.vessel`, which stays spelled `VISIR1_MIT` and therefore keeps
    # naming the same product directory.
    matches = (glob.glob(os.path.join(module_dir, short_fname + '.y*'))
               or glob.glob(os.path.join(module_dir, LEGACY_DIR, short_fname + '.y*')))
    if not matches:
        # D.5: a dedicated exception so callers can distinguish "you typed the
        # wrong job name" from "the YAML is broken". It subclasses
        # FileNotFoundError for backwards compatibility but keeps its own
        # __str__ — plain FileNotFoundError discards the message as soon as
        # `.filename` is set (see Utilita/exceptions.py).
        expected_path = os.path.join(module_dir, short_fname + '.yaml')
        msg, suggestion = _missing_namelist_message(module_dir, module,
                                                    short_fname, expected_path)
        raise NamelistNotFoundError(msg, filename=expected_path, module=module,
                                    job_name=short_fname, suggestion=suggestion)
    namelist_path = matches[0]
    extension = '.yaml' if namelist_path.endswith('.yaml') else '.yml'
    return namelist_path, extension


def report_namelist_error(exc, job_name, module, referenced_by=None):
    """Print a user-facing message for a failed namelist load; return an exit code.

    Every `MAIN_*` entry point funnels its namelist errors through here so the
    six copies of `eprint('Error reading job namelist:\n' + str(e))` cannot
    drift apart again.

    `referenced_by` names the job that pointed at `job_name` — used when the
    missing namelist is one a namelist refers to (a Campi job's `graph:`, a
    Tracce job's `vessel:`) rather than the one passed to `--job`.
    """
    prefix = f'{referenced_by} references {module} namelist {job_name!r}:\n{_MSG_INDENT}' \
        if referenced_by else ''

    if isinstance(exc, NamelistNotFoundError):
        eprint(prefix + str(exc))
    elif isinstance(exc, FileNotFoundError):
        # A namelist the pipeline opened directly, without going through
        # get_namelist_with_extension.
        missing = exc.filename or job_name
        eprint(prefix + f'Namelist {job_name!r} not found for module {module}.\n'
                        f'{_MSG_INDENT}searched : {_short_path(missing)}')
    elif isinstance(exc, NamelistParseError):
        eprint(prefix + f'Cannot parse the {module} namelist {job_name!r}:\n'
                        f'{_MSG_INDENT}{exc}')
    else:
        # Not a user error — keep the traceback so a genuine bug is not
        # disguised as a typo'd job name.
        eprint(prefix + f'Error reading {module} namelist {job_name!r}:\n'
                        f'{_MSG_INDENT}{exc}\n{traceback.format_exc()}')

    return 2

def _eval(_custom):
    try:
        # for common data type int, str, float, division and also numpy expressions
        return eval(_custom) if _custom != 'eval' else _custom
    except (NameError, SyntaxError):
        res = ''
        # comma-separated tuples
        if ',' in _custom:
            res = [x.strip() for x in _custom.split(',')]
        else:
            res = _custom
        return res

def get_default_dict_values(in_dict):
    output = {}
    for key in in_dict.keys():
        dval = in_dict[key]
        output[key] = get_default_dict_values(dval) if isinstance(dval, dict) else _eval(dval)
    return output

def get_values(custom, default, key_path=''):
    result = default

    if custom is not None:
        if isinstance(custom, str):
            if len(custom):
                result = _eval(custom)
        elif isinstance(custom, dict):
            output = {}
            # Walk the template's sub-keys so omitted entries pick up their
            # defaults. A key the template doesn't declare at all has no
            # default to walk, so fall back to the user's own sub-keys —
            # otherwise the whole value would collapse to an empty dict.
            is_templated = isinstance(default, dict)
            for key in (default.keys() if is_templated else custom.keys()):
                # try:
                cval = custom[key] if key in custom else None
                dval = default[key] if is_templated and key in default else None
                output[key] = get_values(cval, dval, f'{key_path}.{key}' if key_path else key)
                # except Exception as e:
                #     raise(f'\t\t\t')
            result = output
        elif isinstance(custom, list):
            # A hand-written namelist never yields a list under yaml.BaseLoader
            # — sequences are written as comma-separated scalars and expanded by
            # `_eval`. A *logged* namelist does: Utilita/logging_utils.py
            # yaml.dump()s the post-processed, in-memory namelist, so real
            # Python lists (start_coords, arrival_coords, dep_delays, ...) come
            # back as YAML sequences when _e_Visualizzazioni re-reads them.
            # Without this branch each one printed a bare "Wrong input type"
            # and collapsed to the template default — None for a key the
            # template does not declare.
            result = [get_values(item, None, f'{key_path}[{i}]')
                      for i, item in enumerate(custom)]
        else:
            eprint(f'Namelist key {key_path or "<root>"!r}: unsupported value type '
                   f'{type(custom).__name__} ({custom!r}) — ignored, keeping the '
                   f'template default {default!r}')
    elif default is None:
        # Neither side has a value (e.g. an undeclared key left empty).
        result = None
    else:
        result = _eval(default) if not isinstance(default, dict) else get_default_dict_values(default)

    return result


def read_default_namelist(namelistDir, module):

    default_file = os.path.join(namelistDir, 'template_%s.yaml' % module)
    # D.5: route through the same helper so a broken template surfaces with
    # its path + line/column rather than a stack trace deep in PyYAML.
    try:
        default = _load_yaml_with_helpful_errors(default_file)
    except FileNotFoundError:
        # Not a user typo: the namelist directory itself is incomplete.
        raise NamelistNotFoundError(
            f'Module template template_{module}.yaml is missing.\n'
            f'{_MSG_INDENT}searched : {_short_path(default_file)}\n'
            f'{_MSG_INDENT}the {_short_path(namelistDir)}/ directory is incomplete.',
            filename=default_file, module=module) from None

    return default


def get_harb_coords(port_code):
    harb_file = get_path('harbour') + 'harbours_DB.csv'
    harb_db = pd.read_csv(harb_file)

    if port_code not in harb_db['harb_code'].values:
        raise Exception(f'Provided port code ({port_code}) not in harbours_DB. Please provide a valid port code and restart.')

    return harb_db[harb_db['harb_code'] == port_code][['lat', 'lon']].values[0].tolist()


def makeForcingString(namelist_forcing):
    forcing_custom_order_list = ['current', 'wave', 'stokes', 'wind', 'leeway']
    forcing_dict = {'current': 'cu',
                    'stokes': 'st',
                    'wave': 'wa',
                    'wind': 'wi',
                    'leeway': 'le'}
    forcing_String = 'F' + '-'.join([forcing_dict[field] for field in forcing_custom_order_list if int(namelist_forcing[field])])
    return forcing_String

def _apply_deprecated_defaults(namelist, module):
    """Resolve the keys `DEPRECATED_KEYS` withdrew from the module template.

    Absent -- the declared value is injected, so the unguarded reads further
    down this function keep working exactly as they did off the template.

    Still declared -- the namelist wins and warns once. Mappings are merged PER
    SUB-KEY (the rule the `fileNames` / `nFilesPerDay` alias below already
    follows): a blank entry falls back to the default rather than becoming None.
    """
    module_str = get_module_str(module)
    for key, default in DEPRECATED_KEYS.get(module, {}).items():
        declared = namelist.get(key)
        if key in namelist:
            pass
            # warn_once(
            #     f'namelist_deprecated_key_{module_str}_{key}',
            #     f'{module_str}: key {key!r} is deprecated and no longer declared '
            #     f'in template_{module}.yaml (value honoured; you can remove it '
            #     f'from your namelist)')
        if isinstance(default, dict):
            merged = dict(default)
            if isinstance(declared, dict):
                for field, value in declared.items():
                    if value is not None and value != '':
                        merged[field] = value
            namelist[key] = munch.munchify(merged)
        elif declared is None or declared == '':
            namelist[key] = default
    return namelist


def namelist_postProc(namelist, module):
    if module == 'Analitiche':
        pass
    elif module == 'Grafi':
        if 'minCoastDistance' not in namelist.bathymetry.keys():
            namelist.bathymetry['minCoastDistance'] = 0
    elif module == 'Campi':
        _apply_deprecated_defaults(namelist, module)
        namelist.anlt_flag = bool(int(namelist.anlt_flag))
        # `fileNames` / `nFilesPerDay` are the modern spellings of
        # `forcing_fileNames` / `forcing_frequency`. Apply them BEFORE the
        # stokes normalisation below (the old order set stokes first and then
        # replaced the whole dict, wiping it), and MERGE rather than replace so
        # a forcing the alias leaves blank keeps its template default instead
        # of becoming None and blowing up `n_days * forcing_frequency[field]`.
        for alias, canonical in (('fileNames', 'forcing_fileNames'),
                                 ('nFilesPerDay', 'forcing_frequency')):
            if alias in namelist and isinstance(namelist[alias], dict):
                for field, value in namelist[alias].items():
                    if value is not None and value != '':
                        namelist[canonical][field] = value
        namelist.forcing.stokes = 0
        namelist.forcing_fileNames.stokes = 0
        namelist.forcing_frequency.stokes = 0
    elif module == 'Navi':
        pass
    elif module == 'Pesi':
        _apply_deprecated_defaults(namelist, module)
        if namelist.vessel == 'VISIR1_MIT' and 'SicilyCanal' in namelist.graph:
            namelist.Sint = 1
        namelist.Tdep = 1  # 0: static shortest path algorithm, 1: dynamic algorithm (default)
        namelist.forcing.stokes = 0
        namelist.forcing.string = makeForcingString(namelist.forcing)
        try:
            namelist.anlt_flag = bool(int(namelist.anlt_flag))
        except Exception:
            namelist.anlt_flag = bool(namelist.anlt_flag)
        namelist.power_levels.iterate = 0
    elif module == 'Tracce':
        _apply_deprecated_defaults(namelist, module)
        if namelist.vessel == 'VISIR1_MIT' and 'SicilyCanal' in namelist.graph:
            # set Sint = 1 for numerical benchmark
            namelist.Sint = 1
        namelist['ETD'] = namelist.departureDateTime
        namelist.opt_routine = 0
        namelist.dep_delays = [namelist.dep_delays] if isinstance(namelist.dep_delays, int) else namelist.dep_delays
        namelist.anlt_flag = bool(int(namelist.anlt_flag))
        namelist.Tdep = 1  # 0: static shortest path algorithm, 1: dynamic algorithm (default)
        namelist.forcing.stokes = 0
        namelist.power_levels.iterate = 0
        namelist.endpoints = str(namelist.endpoints)
        if 'coord' in namelist.endpoints.lower():
            namelist.start_coords = [float(namelist.coords.start_lat)] + [float(namelist.coords.start_lon)]
            namelist.arrival_coords = [float(namelist.coords.end_lat)] + [float(namelist.coords.end_lon)]
            # namelist.port_str = 'portA_portB'
            sla, slo = namelist.start_coords
            ala, alo = namelist.arrival_coords
            # convert_lon = lambda x: str(x)+'E' if x >=0 and x <=180 else (str(x % 180 - 180)+'W' if x > 180 else str(x)+'W')
            # slo_str = convert_lon(slo)
            # alo_str = convert_lon(alo)
            # namelist.port_str = f'{sla}N{slo_str}_{ala}N{alo_str}'
            namelist.port_str = f'{sla}N{slo}E_{ala}N{alo}E'
        elif 'port' in namelist.endpoints.lower():
            # check hard code is in db
            namelist.start_coords = get_harb_coords(str(namelist.portCodes.start))
            namelist.arrival_coords = get_harb_coords(str(namelist.portCodes.arrival))
            namelist.port_str = '_'.join((namelist.portCodes.start, namelist.portCodes.arrival))
        else:
            eprint('endpoints definition not valid')
        namelist.forcing.string = makeForcingString(namelist.forcing)
        namelist.dep_delays = [namelist.dep_delays] if isinstance(namelist.dep_delays, int) else namelist.dep_delays
    elif module == 'Visualizzazioni':
        _apply_deprecated_defaults(namelist, module)
    elif module == 'Validazioni':
        pass
    else:
        myprint('Unknown module - skipping post-processing.')

    return namelist

def unify_campi_namelist_dict(campi_namelist_dict):
    # read all parameters from the first available
    campi_namelist_dict_keys = list(campi_namelist_dict.keys())
    campi_namelist = campi_namelist_dict[campi_namelist_dict_keys[0]]
    if 'forcing_fileNames' not in campi_namelist:
        campi_namelist['forcing_fileNames'] = {forcing: '' for forcing in ['wave', 'stokes', 'current', 'wind']}
    if 'forcing_frequency' not in campi_namelist:
        campi_namelist['forcing_frequency'] = {forcing: 0 for forcing in ['wave', 'stokes', 'current', 'wind']}
    # udapte custom forcing_fileNames for each forcing if provided
    for dict_key in campi_namelist_dict_keys[1:]:
        tmp_campi_namelist = campi_namelist_dict[dict_key]
        if 'forcing' in tmp_campi_namelist:
            campi_namelist.forcing[dict_key] = tmp_campi_namelist.forcing[dict_key]
        if 'forcing_fileNames' in tmp_campi_namelist:
            campi_namelist.forcing_fileNames[dict_key] = tmp_campi_namelist.forcing_fileNames[dict_key]
        if 'forcing_frequency' in tmp_campi_namelist:
            campi_namelist.forcing_frequency[dict_key] = tmp_campi_namelist.forcing_frequency[dict_key]

    return campi_namelist

if __name__ == "__main__":
    module = 'Campi'
    file_name = 'WindTest'
    namelist = read_namelist(file_name, module)

    print(namelist.forcing)
