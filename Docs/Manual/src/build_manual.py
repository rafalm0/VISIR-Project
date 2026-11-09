"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

------------------------------------------------------------------------------
Build Docs/Manual/VISIR-2_userManual.html from the Markdown sources in
Docs/Manual/source/.

    python Docs/Manual/src/build_manual.py              rebuild the page
    python Docs/Manual/src/build_manual.py --check      is the page up to date?

Runs standalone: no PYTHONPATH, no VISIR-2 module, mistune the only
third-party import (declared in visir-venv.yaml).

The sidebar navigation and the in-page table of contents are DERIVED from the
headings. They used to be maintained by hand in three places -- the sidebar,
the <nav class="doc-toc"> and the heading ids themselves -- which is how they
came to disagree.

The output is deterministic: nothing here reads the clock, so a rebuild of
unchanged sources reproduces the file byte for byte and --check is meaningful.
"""
import argparse
import os
import re
import sys

# this file lives in Docs/Manual/src/; everything it reads and writes is
# addressed from Docs/Manual/ above it
HERE = os.path.dirname(os.path.abspath(__file__))
MANUAL = os.path.dirname(HERE)
sys.path.insert(0, HERE)

try:
    import manual_html                                     # noqa: E402
    from manual_markdown import (ManualError,              # noqa: E402
                                 TOC_SENTINEL, make_markdown)
except ImportError as exc:                                 # pragma: no cover
    # the same preflight the Streamlit launchers do: a named dependency beats
    # a bare traceback for someone who only wanted to edit the manual
    if 'mistune' not in str(exc):
        raise
    print('build_manual: mistune is not installed.\n'
          '  It is declared in visir-venv.yaml, so either activate the '
          'environment\n'
          '      conda activate visir-venv\n'
          '  or update it\n'
          '      conda env update -f visir-venv.yaml',
          file=sys.stderr)
    sys.exit(2)

SOURCE_DIR = os.path.join(MANUAL, 'source')
SHELL = os.path.join(HERE, 'page_shell.html')
MANIFEST = os.path.join(SOURCE_DIR, 'manifest.txt')
ANCHORS = os.path.join(HERE, 'anchors.txt')
DEFAULT_OUT = os.path.join(MANUAL, 'VISIR-2_userManual.html')

FRONT_MATTER_KEYS = ('title', 'authors', 'date')

# written verbatim at the top of anchors.txt on --update-anchors: the two
# things a reader of that file needs (why it may not shrink, and how to keep
# an id while renaming its heading) are invisible from inside the repo
ANCHORS_HEADER = """\
# Anchors the published manual exposes. A build FAILS if one of these
# disappears: the visir2-docu site and outside links point at them, and
# this repo cannot see those links.
#
# Renaming or renumbering a heading changes its id. To keep the old
# one, pin it:   ## 10. Contacts & bug reports {#10-contacts-bug-reports}
#
# Regenerate:  python Docs/Manual/src/build_manual.py --update-anchors
"""


class BuildError(Exception):
    """Something is wrong with the sources; the message names the file."""


# ------------------------------------------------------------------- sources

def read_manifest():
    if not os.path.exists(MANIFEST):
        raise BuildError(f'no manifest: {MANIFEST}')
    names = []
    with open(MANIFEST, encoding='utf-8') as fh:
        for line in fh:
            line = line.split('#', 1)[0].strip()
            if line:
                names.append(line)
    if not names:
        raise BuildError(f'{MANIFEST} lists no sections')
    listed = set(names)
    on_disk = {n for n in os.listdir(SOURCE_DIR)
               if n.endswith('.md') and n != 'README.md'}
    for missing in sorted(listed - on_disk):
        raise BuildError(f'{MANIFEST} lists {missing}, which does not exist')
    for orphan in sorted(on_disk - listed):
        raise BuildError(f'source/{orphan} exists but is not in manifest.txt '
                         '(add it, or delete the file)')
    return names


def split_front_matter(text, where):
    """Pull a leading "---" YAML-ish block off the first source file.

    Deliberately a three-key parser rather than a yaml import: the block holds
    the title, the authors and the date, and nothing else is allowed.
    """
    if not text.startswith('---\n'):
        return {}, text
    end = text.find('\n---\n', 3)
    if end < 0:
        raise BuildError(f'{where}: front matter is not closed by "---"')
    meta = {}
    for line in text[4:end + 1].strip().split('\n'):
        if not line.strip():
            continue
        if ':' not in line:
            raise BuildError(f'{where}: front matter needs "key: value", '
                             f'got {line!r}')
        key, value = line.split(':', 1)
        key = key.strip()
        if key not in FRONT_MATTER_KEYS:
            raise BuildError(f'{where}: unknown front-matter key {key!r}; '
                             f'allowed are {", ".join(FRONT_MATTER_KEYS)}')
        meta[key] = value.strip()
    return meta, text[end + 5:]


def load_sources(names):
    """Concatenate every section into one Markdown document.

    One document, one parse: a footnote reference only resolves against a
    definition parsed in the same pass, and footnote 1 is defined in Sect.5
    while 2 and 3 are referenced from Sect.7.
    """
    meta, chunks = {}, []
    for i, name in enumerate(names):
        path = os.path.join(SOURCE_DIR, name)
        with open(path, encoding='utf-8') as fh:
            text = fh.read()
        if i == 0:
            meta, text = split_front_matter(text, f'source/{name}')
        chunks.append(text.strip('\n'))
    for key in FRONT_MATTER_KEYS:
        if key not in meta:
            raise BuildError(f'source/{names[0]}: front matter is missing '
                             f'"{key}:"')
    return meta, '\n\n'.join(chunks) + '\n'


# ----------------------------------------------------------------- assembly

def build_nav(headings):
    """The sidebar and the in-page table of contents, from the headings."""
    side, rows = [], []
    for level, _html, plain, anchor in headings:
        if level not in (2, 3):
            continue
        label = plain
        side.append(f'<a class="lvl{level}" href="#{anchor}">{label}</a>')
        cls = 'toc-row toc-sub' if level == 3 else 'toc-row'
        rows.append(f'<li class="{cls}"><a href="#{anchor}">{label}</a></li>')
    toc = ('<nav class="doc-toc">\n<ol class="toc">\n'
           + '\n'.join(rows) + '\n</ol>\n</nav>\n')
    return '\n'.join(side), toc


def section_ids(headings):
    """{"6": "6-suite-structure", "8.1": "8-1-a-grafi", ...} for linkify."""
    out = {}
    for level, _html, plain, anchor in headings:
        m = re.match(r'\s*(\d+(?:\.\d+)?)', plain)
        if m:
            out.setdefault(m.group(1), anchor)
    return out


def assemble():
    names = read_manifest()
    meta, markdown = load_sources(names)
    md = make_markdown()
    content = md(markdown)
    renderer = md.renderer

    nav_list, toc = build_nav(renderer.headings)
    if TOC_SENTINEL not in content:
        raise BuildError('no "```contents" block in the sources, so the page '
                         'would have no table of contents')
    content = content.replace(TOC_SENTINEL, toc)

    with open(SHELL, encoding='utf-8') as fh:
        page = fh.read()
    for token, value in (('{{title}}', meta['title']),
                         ('{{authors}}', meta['authors']),
                         ('{{date}}', meta['date']),
                         ('{{nav_list}}', nav_list),
                         ('{{content}}', content)):
        page = page.replace(token, value)
    left = re.findall(r'\{\{\w+\}\}', page)
    if left:
        raise BuildError(f'page_shell.html has unfilled tokens: {left}')

    tree = manual_html.parse(page)
    fig_ids = {anchor for anchor, _n, _img in renderer.figures}
    xrefs = manual_html.linkify(tree, section_ids(renderer.headings),
                                fig_ids, set(renderer.ref_ids))
    page = manual_html.layout(tree)

    stats = dict(renderer.stats)
    # links inside a directive (the mailto: in the address block) are rendered
    # by the inline instance, so its tallies belong in the same report
    for key, value in renderer.inline_md.renderer.stats.items():
        stats[key] = stats.get(key, 0) + value
    stats.update(sections=sum(1 for h in renderer.headings if h[0] == 2),
                 subsections=sum(1 for h in renderer.headings if h[0] == 3),
                 figures=len(renderer.figures), references=len(renderer.ref_ids),
                 xrefs=xrefs, files=len(names))
    return page, renderer, stats


# --------------------------------------------------------------- validation

def validate(page, renderer, check_published=True):
    """Every fault in the built page, raised together.

    check_published=False drops only the comparison against anchors.txt --
    what --update-anchors needs, since it is *about* to retire an anchor.
    Every other check still bites, so the anchor list is never rewritten
    from a page that is broken in some other way.
    """
    ids = set(re.findall(r'\bid="([^"]+)"', page))
    problems = []

    for href in sorted(set(re.findall(r'href="#([^"]+)"', page))):
        if href not in ids:
            problems.append(f'link to #{href}, but nothing has that id')

    if check_published and os.path.exists(ANCHORS):
        with open(ANCHORS, encoding='utf-8') as fh:
            published = {ln.split('#', 1)[0].strip() for ln in fh}
        published.discard('')
        lost = sorted(published - ids)
        if lost:
            problems.append(
                'these published anchors no longer exist: '
                + ', '.join(lost)
                + '\n    External sites link to them. Pin the heading id with '
                  '"{#the-old-id}",\n    or, if the anchor really is being '
                  'retired, rerun with --update-anchors.')
        for extra in sorted(ids - published):
            print(f'  note: new anchor #{extra} '
                  '(run --update-anchors once it is meant to stay)')

    for anchor, number, image in renderer.figures:
        path = os.path.join(MANUAL, image)
        if not os.path.exists(path):
            problems.append(f'{anchor}: no such image {image}')
        pattern = (r'<figcaption><strong>Fig\.' + re.escape(number)
                   + r'\s*</strong>')
        if not re.search(pattern, page):
            problems.append(f'{anchor}: caption does not start with Fig.{number}')

    for asset in re.findall(r'(?:href|src)="(assets/[^"]+)"', page):
        if not os.path.exists(os.path.join(MANUAL, asset)):
            problems.append(f'missing asset {asset}')

    if problems:
        raise BuildError('\n  '.join(['the page is not valid:'] + problems))
    return ids


# ---------------------------------------------------------------------- CLI

def report(stats, quiet):
    if quiet:
        return
    print('  sections {sections} (+{subsections} subsections)   '
          'figures {figures}   cross-refs {xrefs}'.format(**stats))
    print('  code blocks {code_blocks}   inline commands {commands}   '
          '[TO UPDATE] notes {todos}'.format(**stats))
    print('  external links {external_links}   references {references}   '
          'source files {files}'.format(**stats))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('---\n')[-1].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='exit codes: 0 ok, 1 out of date (--check), 2 bad sources')
    ap.add_argument('--check', action='store_true',
                    help='compare with the file on disk and write nothing; '
                         'exit 0 if up to date, 1 if stale')
    ap.add_argument('--out', default=DEFAULT_OUT, metavar='PATH',
                    help='write somewhere else (default: %(default)s)')
    ap.add_argument('--update-anchors', action='store_true',
                    help='rewrite src/anchors.txt from this build')
    ap.add_argument('--quiet', action='store_true', help='errors only')
    args = ap.parse_args(argv)

    try:
        page, renderer, stats = assemble()
        ids = validate(page, renderer, check_published=not args.update_anchors)
    except (BuildError, ManualError) as exc:
        print(f'build_manual: {exc}', file=sys.stderr)
        return 2

    if args.update_anchors:
        with open(ANCHORS, 'w', encoding='utf-8') as fh:
            fh.write(ANCHORS_HEADER)
            fh.write('\n'.join(sorted(ids)) + '\n')
        print(f'wrote {os.path.relpath(ANCHORS, MANUAL)} ({len(ids)} anchors)')

    old = None
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as fh:
            old = fh.read()

    if args.check:
        if old == page:
            if not args.quiet:
                print(f'{os.path.basename(args.out)} is up to date')
            return 0
        print(f'{os.path.basename(args.out)} is OUT OF DATE '
              '- run python Docs/Manual/src/build_manual.py', file=sys.stderr)
        if old is not None:
            import difflib
            diff = list(difflib.unified_diff(
                old.splitlines(), page.splitlines(), 'on disk', 'rebuilt',
                n=0, lineterm=''))
            print('\n'.join(diff[:40]), file=sys.stderr)
        return 1

    if old == page:
        if not args.quiet:
            print(f'{os.path.basename(args.out)} unchanged')
            report(stats, args.quiet)
        return 0

    with open(args.out, 'w', encoding='utf-8') as fh:
        fh.write(page)
    if not args.quiet:
        print(f'wrote {os.path.basename(args.out)} ({len(page) / 1000:.1f} kB)')
        report(stats, args.quiet)
    return 0


if __name__ == '__main__':
    sys.exit(main())
