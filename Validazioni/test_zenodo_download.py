"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the Zenodo fetch in Validazioni/utils_Validazioni.py.

The benchmark data lives on Zenodo and is downloaded on demand. In September
2026 Zenodo's bot protection began answering the default `python-requests`
User-Agent with a 403 HTML page. Because `download_file` never checked the
status code, that 763-byte page was written to disk under the `.zip` name and
the failure only surfaced much later, and misleadingly, as

    zipfile.BadZipFile: File is not a zip file

Worse, the corrupt file then satisfied the `os.path.exists` cache check, so
every subsequent run reused it instead of re-fetching.

These tests pin both halves of that fix, and the separate unpack bug: an
empty extraction directory left behind by a previous run must not be mistaken
for an unpacked archive. No network access: `requests.get` is stubbed
throughout.
"""
import io
import os
import zipfile
from types import SimpleNamespace

import pytest

from Validazioni import utils_Validazioni
from Validazioni.utils_Validazioni import download_and_unzip_job_data, download_file


ZENODO_403_PAGE = (
    b'\n          <html>\n          <head><title>403 Forbidden</title></head>\n'
    b'          <body><h1>403 Forbidden</h1></body>\n          </html>\n'
)


class _Response:
    """Minimal stand-in for a streamed requests.Response."""

    def __init__(self, status_code, body, headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {'content-length': str(len(body))}

    def iter_content(self, block_size):
        for start in range(0, len(self._body), block_size):
            yield self._body[start:start + block_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise utils_Validazioni.requests.HTTPError(
                f'{self.status_code} Client Error')


def _zip_bytes(members=('stub/dummy.txt',)):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as archive:
        for name in members:
            archive.writestr(name, 'x')
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# download_file
# --------------------------------------------------------------------------- #

def test_download_sends_an_explicit_user_agent(tmp_path, monkeypatch):
    """An anonymous client is refused by Zenodo, so we must identify ourselves."""
    seen = {}

    def _get(url, stream=False, headers=None, **kwargs):
        seen['headers'] = headers
        return _Response(200, _zip_bytes())

    monkeypatch.setattr(utils_Validazioni.requests, 'get', _get)

    download_file('https://example.invalid/', 'stub.zip', str(tmp_path))

    assert seen['headers'], 'no headers were sent'
    user_agent = seen['headers'].get('User-Agent', '')
    assert 'VISIR' in user_agent
    assert 'python-requests' not in user_agent


def test_download_raises_on_a_forbidden_response(tmp_path, monkeypatch):
    """A 403 must fail here, not silently become a corrupt .zip."""
    monkeypatch.setattr(
        utils_Validazioni.requests, 'get',
        lambda url, stream=False, headers=None, **kwargs:
        _Response(403, ZENODO_403_PAGE,
                  {'content-length': str(len(ZENODO_403_PAGE)),
                   'content-type': 'text/html; charset=utf-8'}))

    with pytest.raises(utils_Validazioni.requests.HTTPError):
        download_file('https://example.invalid/', 'stub.zip', str(tmp_path))


def test_download_does_not_leave_an_error_page_named_zip(tmp_path, monkeypatch):
    """The regression in one line: no .zip on disk unless the fetch succeeded."""
    monkeypatch.setattr(
        utils_Validazioni.requests, 'get',
        lambda url, stream=False, headers=None, **kwargs:
        _Response(403, ZENODO_403_PAGE))

    with pytest.raises(Exception):
        download_file('https://example.invalid/', 'stub.zip', str(tmp_path))

    written = tmp_path / 'stub.zip'
    assert not written.exists() or zipfile.is_zipfile(written)


def test_successful_download_writes_a_valid_archive(tmp_path, monkeypatch):
    payload = _zip_bytes(('stub/a.txt', 'stub/b.txt'))
    monkeypatch.setattr(
        utils_Validazioni.requests, 'get',
        lambda url, stream=False, headers=None, **kwargs: _Response(200, payload))

    out_path = download_file('https://example.invalid/', 'stub.zip', str(tmp_path))

    assert zipfile.is_zipfile(out_path)
    with zipfile.ZipFile(out_path) as archive:
        assert sorted(archive.namelist()) == ['stub/a.txt', 'stub/b.txt']


# --------------------------------------------------------------------------- #
# The cache check in download_and_unzip_job_data
# --------------------------------------------------------------------------- #

STUB_FILE = '__namelist/_a_Grafi/stub_job.yaml'


@pytest.fixture
def stub_group(tmp_path, monkeypatch):
    """Wire download_and_unzip_job_data to a throwaway group.

    `files` declares one real installable path on purpose. With `files: []` the
    `missing` list is empty by construction, so the `for attempt in (1, 2)`
    retry always breaks on the first pass and the closing
    `raise FileNotFoundError` is unreachable — the unpack half of the bug would
    not be exercised at all, however many cache tests were added.

    `unzip_file` and `move_files_for_run` are stubbed so a test can choose on
    which attempt the install starts working.
    """
    calls = []
    unzips = []
    warnings = []
    state = {'attempts': 0, 'succeed_from': 1}

    def _download_file(url, filename, out_dir):
        calls.append(filename)
        out_path = f'{out_dir}/{filename}'
        with open(out_path, 'wb') as handle:
            handle.write(_zip_bytes())
        return out_path

    def _unzip_file(in_dir, in_fname, out_dir=''):
        unzips.append(in_fname)
        target = os.path.join(in_dir, in_fname.replace('.zip', ''))
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, 'dummy.txt'), 'w') as handle:
            handle.write('x')

    def _move_files_for_run(base_path, zip_out_dir, *args, **kwargs):
        state['attempts'] += 1
        if state['attempts'] >= state['succeed_from']:
            dest = os.path.join(base_path, STUB_FILE)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, 'w') as handle:
                handle.write('graph: stub\n')

    monkeypatch.setattr(utils_Validazioni, 'get_path',
                        lambda key: str(tmp_path) + '/__namelist/')
    monkeypatch.setattr(utils_Validazioni, 'zenodo_files_dict', {
        'Test': {'grp': {'short': {'url': 'https://example.invalid/',
                                   'filename': 'stub.zip',
                                   'files': [STUB_FILE]}}}})
    monkeypatch.setattr(utils_Validazioni, 'download_file', _download_file)
    monkeypatch.setattr(utils_Validazioni, 'unzip_file', _unzip_file)
    monkeypatch.setattr(utils_Validazioni, 'move_files_for_run', _move_files_for_run)
    # Captured rather than logged: the retry warning fires by design here and
    # the suite streams logs at WARNING, so this keeps the console clean while
    # asserting on the exact message.
    monkeypatch.setattr(utils_Validazioni, 'myWprint',
                        lambda msg, *a, **k: warnings.append(msg))
    return SimpleNamespace(calls=calls, unzips=unzips, state=state,
                           warnings=warnings,
                           cache_dir=tmp_path / 'zenodo_download',
                           base_path=tmp_path)


def test_archive_is_fetched_when_absent(stub_group):
    download_and_unzip_job_data('Test', 'grp', short_run=True)

    assert stub_group.calls == ['stub.zip']


def test_valid_cached_archive_is_reused(stub_group):
    stub_group.cache_dir.mkdir(parents=True, exist_ok=True)
    (stub_group.cache_dir / 'stub.zip').write_bytes(_zip_bytes())

    download_and_unzip_job_data('Test', 'grp', short_run=True)

    assert stub_group.calls == [], 'a valid cached archive was re-downloaded'


def test_corrupt_cached_archive_is_refetched(stub_group):
    """The poisoned-cache half of the bug.

    A previous run served a 403 page left `stub.zip` on disk with HTML in it.
    `os.path.exists` was satisfied by that file, so the download was skipped
    and every later run failed on the same corrupt bytes.
    """
    stub_group.cache_dir.mkdir(parents=True, exist_ok=True)
    (stub_group.cache_dir / 'stub.zip').write_bytes(ZENODO_403_PAGE)

    download_and_unzip_job_data('Test', 'grp', short_run=True)

    assert stub_group.calls == ['stub.zip'], 'a corrupt cached archive was reused'
    assert zipfile.is_zipfile(stub_group.cache_dir / 'stub.zip')


# --------------------------------------------------------------------------- #
# The unpack half: "the extraction directory exists" is not "already unpacked"
# --------------------------------------------------------------------------- #

def test_an_empty_extraction_shell_does_not_skip_the_unzip(stub_group):
    """`move_files_for_run` deletes the extraction directory when it finishes,
    and an empty shell can survive that or be re-created by a syncing
    filesystem (this repo lives in Dropbox). The old code read "the directory
    exists" as "already unpacked", skipped the unzip, and every move then
    failed into a bare `except: pass` — so the function printed DONE having
    installed nothing and all 11 Numerical jobs died with "namelist not found".

    An observed shell held three EMPTY subdirectories, so no existence
    heuristic catches it; only checking the declared files does.
    """
    stub_group.cache_dir.mkdir(parents=True, exist_ok=True)
    (stub_group.cache_dir / 'stub.zip').write_bytes(_zip_bytes())
    (stub_group.cache_dir / 'stub').mkdir()          # the empty shell

    download_and_unzip_job_data('Test', 'grp', short_run=True)

    assert stub_group.unzips == ['stub.zip'], \
        'an empty extraction directory must not be taken for an unpacked one'
    assert (stub_group.base_path / STUB_FILE).exists()


def test_a_failed_unpack_is_retried_once_with_a_warning(stub_group):
    """First unpack installs nothing; the run must clear the extraction
    directory, retry, and say so rather than continuing silently."""
    stub_group.state['succeed_from'] = 2

    download_and_unzip_job_data('Test', 'grp', short_run=True)

    assert stub_group.state['attempts'] == 2
    assert stub_group.unzips == ['stub.zip', 'stub.zip'], \
        'the extraction directory must be cleared and re-unzipped on retry'
    assert len(stub_group.warnings) == 1
    assert 'clearing the extraction directory and retrying once' in stub_group.warnings[0]
    assert '1 file(s) missing' in stub_group.warnings[0]
    assert (stub_group.base_path / STUB_FILE).exists()


def test_an_unpack_that_installs_nothing_raises(stub_group):
    """The failure that used to be swallowed: after the retry the declared
    files are still absent, so this must raise and name them instead of
    printing DONE."""
    stub_group.state['succeed_from'] = 99

    with pytest.raises(FileNotFoundError) as info:
        download_and_unzip_job_data('Test', 'grp', short_run=True)

    assert 'did not install these files' in str(info.value)
    assert STUB_FILE in str(info.value)
    assert stub_group.state['attempts'] == 2, 'must attempt exactly twice'
