"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

------------------------------------------------------------------------------
The Markdown dialect the user manual is written in, and the renderer that
turns it into the exact HTML the published page uses.

The rule throughout: anything the reader sees but an author never edits is
GENERATED, and an author must never type it -- the heading ids, the "up top"
pills, the "#" anchors, the list markers, the Notes section, and every
Fig.N / Sect.N / [N] cross-reference (those are added afterwards by
manual_html.linkify).

Beyond CommonMark there are exactly two new pieces of inline grammar --
  $`cmd`          an inline shell command, which grows a copy button
  ## Title {#id}  a pinned heading id
-- and six fenced blocks, each a plain ``` fence with an info string so the
content stays visible even if its handler ever goes missing:

    ```figure     key: value form; see FIGURE_KEYS
    ```columns    "|"-separated rows -> <table class="cols">, no <thead>
    ```centred    one line per <p class="centred">
    ```address    one line per <p> inside <address class="postal">
    ```contents   placeholder for the generated table of contents
    ```           no info string -> <pre class="code">, a console block

A paragraph beginning "[TO UPDATE]" becomes the highlighted editorial note.
"""
import html
import re

import mistune
from mistune.renderers.html import HTMLRenderer
from mistune.util import escape as _escape

from manual_html import slug

# The manual inherited Word's 0-based footnotes, but footnotes() emits a plain
# <ol>, which every browser numbers from 1 -- so the markers in the prose read
# 0..3 against notes that read 1..4. Renumbered from 1 on 2026-09-23, retiring
# the published #fn-0 and #fnref-0 anchors; see src/anchors.txt.
FOOTNOTE_START = 1

# every banner comment in the published page is exactly this wide
BANNER_WIDTH = 74

BULLET_GLYPH = '●'          # U+25CF BLACK CIRCLE, not the smaller U+2022

TOC_SENTINEL = '<!--#contents-->'

FIGURE_KEYS = ('number', 'image', 'alt', 'caption', 'width', 'aspect', 'focus')


def esc(text):
    """Escape for HTML text, leaving quotes alone.

    mistune escapes '"' to '&quot;' by default; the published page carries
    literal quotes in its prose (the VISIR acronym in Sect.2, the four
    [TO UPDATE] notes), so quoting must be off for the rebuild to match.
    """
    return _escape(text, quote=False)


def _letters(n):
    out = ''
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(ord('a') + rem) + out
    return out


def _roman(n):
    vals = ((1000, 'm'), (900, 'cm'), (500, 'd'), (400, 'cd'), (100, 'c'),
            (90, 'xc'), (50, 'l'), (40, 'xl'), (10, 'x'), (9, 'ix'),
            (5, 'v'), (4, 'iv'), (1, 'i'))
    out = ''
    for v, sym in vals:
        while n >= v:
            out += sym
            n -= v
    return out


def list_marker(ordered, bullet, depth, n):
    """The marker text for item n.

    Unordered lists are a bullet at every depth. For ordered lists the
    DELIMITER is the one the author typed -- '1.' in Quick run and in the
    reference list, '1)' in Navi 8.6 -- and only the ordinal style follows the
    nesting: decimal, then letters, then romans, which is what turns a plain
    three-deep Markdown list into 1) / a) / i).
    """
    if not ordered:
        return BULLET_GLYPH
    if bullet == ')':
        body = (str(n), _letters(n), _roman(n))[min(depth, 2)]
    else:
        body = str(n)
    return body + bullet


class ManualRenderer(HTMLRenderer):
    """Emits the published page's markup, not mistune's defaults."""

    def __init__(self, reference_section='11-references'):
        super().__init__(escape=False)
        self.reference_section = reference_section
        self.reset()

    def reset(self):
        self.headings = []       # [(level, title_html, plain, anchor)]
        self.figures = []        # [(anchor, number)]
        self.ref_ids = []
        self.stats = {k: 0 for k in
                      ('code_blocks', 'commands', 'todos', 'external_links',
                       'columns', 'centred', 'address')}
        self._section = None     # anchor of the current h2

    # ---------------------------------------------------------------- inline

    def text(self, text):
        return esc(text)

    def codespan(self, text):
        return '<code>' + esc(text) + '</code>'

    def softbreak(self):
        """A newline inside a paragraph becomes a space, not a newline.

        This is what lets an author hard-wrap the Markdown at 80 columns for
        readable diffs while the generated page keeps each paragraph on one
        line, exactly as the published manual has it. Rendering is unaffected
        either way -- the browser collapses both to a single space.
        """
        return ' '

    def command(self, text):
        """$`...` -- an inline console command, clickable to copy."""
        self.stats['commands'] += 1
        return '<code class="cmd">' + esc(text) + '</code>'

    def link(self, text, url, title=None):
        href = self.safe_url(url)
        if href.startswith('#'):
            return f'<a href="{href}">{text}</a>'
        self.stats['external_links'] += 1
        return (f'<a href="{href}" target="_blank" '
                f'rel="noopener noreferrer">{text}</a>')

    # ----------------------------------------------------------------- block

    def heading(self, text, level, **attrs):
        anchor = attrs.get('visir_pin') or slug(text)
        # `text` is rendered inline HTML, so the tag-stripped form is still
        # escaped: that is what the sidebar and the table of contents want.
        # The banner comment is a comment, and carries the plain characters.
        plain = re.sub(r'<[^>]+>', '', text)
        bare = html.unescape(plain)
        self.headings.append((level, text, plain, anchor))
        if level == 1:
            return f'<h1 id="{anchor}">{text}</h1>\n'
        if level == 2:
            self._section = anchor
        pad = '=' * max(3, BANNER_WIDTH - 10 - len(bare))
        banner = f'<!-- {bare} {pad} -->\n' if level == 2 else ''
        return (banner
                + f'<h{level} id="{anchor}">'
                + '<a class="totop" href="#top" title="Back to top">'
                  '&#8593;&nbsp;top</a>'
                + text
                + f'<a class="anchor" href="#{anchor}" aria-hidden="true">#</a>'
                + f'</h{level}>\n')

    def paragraph(self, text):
        if text.startswith('[TO UPDATE]'):
            self.stats['todos'] += 1
            return f'<p class="todo"><strong>{text}</strong></p>\n'
        return f'<p>{text}</p>\n'

    def block_code(self, code, info=None):
        """A console block: bare <pre class="code">, nothing inside it.

        No <code> wrapper and no highlighting -- manual-copy.js clears the
        <pre>'s textContent on load and rebuilds it one <span> per line, so
        any markup put in here is destroyed anyway, and a <code> child would
        pick up the inline code pill styling before the script runs.
        The body is indented to match the published page.
        """
        self.stats['code_blocks'] += 1
        body = '\n'.join('    ' + ln if ln.strip() else ln
                         for ln in code.rstrip('\n').split('\n'))
        return f'<pre class="code">{esc(body)}</pre>\n'

    # ------------------------------------------------------------ list mode
    #
    # Handled through render_token rather than list()/list_item(), because the
    # marker needs the list's bullet character and nesting depth and those are
    # only on the *list* token -- render_token forwards `attrs` to list() but
    # `bullet` is a sibling of it, and list_item() is told neither.

    def render_token(self, token, state):
        if token['type'] == 'list':
            return self._render_list(token, state)
        return super().render_token(token, state)

    def _render_list(self, token, state):
        ordered = token['attrs']['ordered']
        depth = token['attrs']['depth']
        bullet = token['bullet']
        tag = 'ol' if ordered else 'ul'
        refs = ordered and depth == 0 and self._section == self.reference_section
        out = []
        for n, item in enumerate(token['children'], 1):
            marker = list_marker(ordered, bullet, depth, n)
            attr = ''
            if refs:
                anchor = f'ref-{n}'
                self.ref_ids.append(anchor)
                attr = f' id="{anchor}"'
            body = self._render_item(item, state)
            out.append(f'<li{attr}><span class="mk">{marker}</span>'
                       f'{body}</li>\n')
        return f'<{tag} class="man">\n' + ''.join(out) + f'</{tag}>\n'

    def _render_item(self, item, state):
        """A list item's body.

        A loose list makes mistune wrap *every* paragraph of every item,
        including the first. The published page keeps an item's lead text bare
        inside the <li> and marks only the continuations, which is what picks
        up p.cont's tighter margins instead of the global p margin.
        """
        parts = []
        seen_text = False
        for child in item['children']:
            kind = child['type']
            if kind in ('paragraph', 'block_text'):
                inner = self.render_tokens(child['children'], state)
                if seen_text:
                    parts.append(f'<p class="cont">{inner}</p>\n')
                else:
                    parts.append(inner)
                    seen_text = True
            else:
                parts.append(self.render_token(child, state))
        return ''.join(parts)

    # ------------------------------------------------------------- footnotes

    def footnote_ref(self, key, index):
        i = index - 1 + FOOTNOTE_START
        return f'<sup class="fnref" id="fnref-{i}"><a href="#fn-{i}">{i}</a></sup>'

    def footnotes(self, text):
        pad = '=' * max(3, BANNER_WIDTH - 10 - len('Notes'))
        return ('<hr>\n<section class="footnotes">\n'
                f'<!-- Notes {pad} -->\n'
                '<h2 id="notes">'
                '<a class="totop" href="#top" title="Back to top">'
                '&#8593;&nbsp;top</a>Notes</h2>\n'
                f'<ol>\n{text}</ol>\n</section>\n')

    def footnote_item(self, text, key, index):
        i = index - 1 + FOOTNOTE_START
        body = text.strip()
        # a single-paragraph note sits bare in the <li>: .footnotes has no p
        # reset, so a wrapper would add a visible 1em gap under every note
        if body.startswith('<p>') and body.endswith('</p>') \
                and '<p>' not in body[3:]:
            body = body[3:-4]
        return (f'<li id="fn-{i}">{body} '
                f'<a class="fnback" href="#fnref-{i}" title="Back to text">'
                '&#8617;</a></li>\n')


class ManualError(Exception):
    """A fault in the Markdown sources, reported with the offending text."""


# --------------------------------------------------------------- directives
#
# Each is a plain ``` fence with an info string, so an unhandled one still
# renders as a visible code block rather than disappearing.

def _key_values(body, allowed, what):
    out = {}
    for line in body.strip('\n').split('\n'):
        if not line.strip():
            continue
        if ':' not in line:
            raise ManualError(f'{what}: expected "key: value", got {line!r}')
        key, value = line.split(':', 1)
        key = key.strip()
        if key not in allowed:
            raise ManualError(f'{what}: unknown key {key!r}; '
                              f'allowed are {", ".join(allowed)}')
        if key in out:
            raise ManualError(f'{what}: duplicate key {key!r}')
        out[key] = value.strip()
    return out


def _figure(renderer, body, inline):
    opts = _key_values(body, FIGURE_KEYS, 'figure')
    for required in ('number', 'image', 'caption', 'width'):
        if required not in opts:
            raise ManualError(f'figure: missing "{required}:"')
    number, image = opts['number'], opts['image']
    anchor = f'fig-{number}'
    renderer.figures.append((anchor, number, image))
    style = f"--w:{opts['width']}"
    cls = ''
    if 'aspect' in opts:
        cls = ' class="crop"'
        style += f";--ar:{opts['aspect']}"
        if 'focus' in opts:
            style += f";--op:{opts['focus']}"
    alt = opts.get('alt', f'Fig.{number} - {opts["caption"]}')
    caption = inline(opts['caption'])
    return (f'<figure id="{anchor}"{cls} style="{style}">\n'
            f'<img src="{image}" alt="{esc(alt)}" loading="lazy">\n'
            f'<figcaption><strong>Fig.{number}</strong> {caption}'
            '</figcaption>\n</figure>\n')


def _columns(renderer, body, inline):
    rows = [ln for ln in body.strip('\n').split('\n') if ln.strip()]
    renderer.stats['columns'] += 1
    width = None
    out = []
    for row in rows:
        cells = [c.strip() for c in row.split('|')]
        if width is None:
            width = len(cells)
        elif len(cells) != width:
            raise ManualError(
                f'columns: row has {len(cells)} cells, expected {width}: {row!r}')
        tds = ''.join(f'<td>{inline(c)}</td>\n' for c in cells)
        out.append(f'<tr>\n{tds}</tr>\n')
    return '<table class="cols">\n' + ''.join(out) + '</table>\n'


def _lines_block(renderer, body, inline, stat, wrap, wrap_attrs, cls):
    renderer.stats[stat] += 1
    attr = f' class="{cls}"' if cls else ''
    ps = ''.join(f'<p{attr}>{inline(ln.strip())}</p>\n'
                 for ln in body.strip('\n').split('\n') if ln.strip())
    if not wrap:
        return ps
    return f'<{wrap}{wrap_attrs}>\n{ps}</{wrap}>\n'


DIRECTIVES = {
    'figure': _figure,
    'columns': _columns,
    'centred': lambda r, b, i: _lines_block(
        r, b, i, 'centred', None, '', 'centred'),
    'address': lambda r, b, i: _lines_block(
        r, b, i, 'address', 'address', ' class="postal"', None),
    'contents': lambda r, b, i: TOC_SENTINEL + '\n',
}


class DirectiveRenderer(ManualRenderer):
    """ManualRenderer plus the fenced directives.

    block_code dispatches on the info string, so a directive is just a fence
    and needs no separate block grammar. Inline content inside a directive is
    run back through the same Markdown instance, which is how *emphasis*,
    `code` and <mail@host> keep working inside a caption or an address.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inline_md = None    # set by make_markdown()

    def _inline(self, text):
        html = self.inline_md(text).strip()
        if html.startswith('<p>') and html.endswith('</p>'):
            html = html[3:-4]
        return html

    def block_code(self, code, info=None):
        name = (info or '').strip()
        if not name:
            return super().block_code(code, info)
        if name not in DIRECTIVES:
            raise ManualError(
                f'unknown block type ```{name}; known types are '
                + ', '.join(sorted(DIRECTIVES)))
        return DIRECTIVES[name](self, code, self._inline)


# ------------------------------------------------------------------ plugins

CMD_PATTERN = r'\$(?P<cmd_ticks>`+)(?P<cmd_text>.+?)(?P=cmd_ticks)'
# the manual's own anchors start with a digit ("8-1-a-grafi"), which is a
# legal HTML5 id, so the first character must not be restricted to a letter
PIN_PATTERN = re.compile(r'\s*\{#(?P<anchor>[-\w.:]+)\}\s*$')


def _plugin_command(md):
    """$`...` -> <code class="cmd">, registered ahead of codespan."""

    def parse(inline, m, state):
        state.append_token({'type': 'command', 'raw': m.group('cmd_text')})
        return m.end()

    md.inline.register('command', CMD_PATTERN, parse, before='codespan')


def _plugin_heading_pin(md):
    """"## Title {#id}" pins the heading id instead of deriving it."""

    def before_render(md_, state):
        # at this point a heading token still carries its raw `text`; inline
        # parsing into `children` happens later, during rendering
        for token in state.tokens:
            if token['type'] != 'heading' or 'text' not in token:
                continue
            m = PIN_PATTERN.search(token['text'])
            if m:
                token.setdefault('attrs', {})['visir_pin'] = m.group('anchor')
                token['text'] = token['text'][:m.start()]
        return state

    md.before_render_hooks.append(before_render)


def make_markdown(renderer=None):
    """The manual's Markdown instance."""
    renderer = renderer or DirectiveRenderer()
    md = mistune.create_markdown(
        renderer=renderer,
        # no 'url' plugin: a bare URL in the prose stays plain text, which is
        # how the manual has always shown the one in the last footnote. Write
        # <https://...> for a link.
        plugins=['footnotes', _plugin_command, _plugin_heading_pin],
    )
    # a second, directive-free instance for inline content inside a directive
    renderer.inline_md = mistune.create_markdown(
        renderer=ManualRenderer(),
        plugins=[_plugin_command],
    )
    return md
