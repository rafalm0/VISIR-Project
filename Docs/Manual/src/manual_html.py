"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

------------------------------------------------------------------------------
Two whole-page passes over the assembled user manual, plus the shallow HTML
parser both are built on. Used by build_manual.py; no VISIR-2 module is
imported, so this file runs with no PYTHONPATH.

  parse()    a lossless shallow parse: every node keeps the exact source text
             it came from, so anything neither pass touches is written back
             byte for byte.
  linkify()  "Fig.3", "Sect. 6" and "[1]" are typed as plain prose in the
             Markdown sources. They are matched in the running text and
             resolved against the ids the headings, figures and reference
             items carry, so an author never hand-writes a cross-reference.
  layout()   writes the page out indented. Whitespace goes ONLY between
             block-level elements, where CSS discards it again -- which is why
             the inside of a <p>, a heading, an <li> or a <pre> is never
             reflowed: a newline there would become a rendered space.

Both passes came from the retired .docx converter that produced the first
version of this page. Keeping layout() identical to that one is what lets the
Markdown rebuild reproduce the published page byte for byte.
"""
import html
import re

VOID = {'img', 'br', 'hr', 'meta', 'link', 'input', 'source', 'col'}
RAW = {'style', 'script'}

# whitespace between these is discarded by the layout engine, so the file can
# be indented along them without moving a pixel. Everything else -- <a>, <em>,
# <code>, <span>, plain text -- is inline, where a newline would collapse to a
# rendered space, and is therefore left on one line exactly as emitted.
# 'link' is here so the stylesheet <link> gets its own line rather than being
# glued onto the <meta> before it.
BLOCK = {'html', 'head', 'body', 'meta', 'link', 'title', 'style', 'script',
         'div', 'main', 'nav', 'section', 'address', 'figure', 'figcaption',
         'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'hr', 'ol', 'ul', 'li',
         'table', 'thead', 'tbody', 'tr', 'td', 'th', 'img', 'input', 'label'}

# the sidebar links are display:block, so a newline between them changes
# nothing -- and one link per line is what makes the navigation readable
ONE_PER_LINE = ('id="nav-list"',)

# a cross-reference inside one of these is not a cross-reference: <a> would
# nest links, <figcaption> and the headings are the targets themselves, and
# <nav> is the table of contents
NO_XREF = {'a', 'nav', 'style', 'script', 'title', 'figcaption', 'pre',
           'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
# a [TO UPDATE] note sits directly under the figure it is about, so linking
# its "Fig.N" back to the image two lines up is noise, not navigation
NO_XREF_MARKERS = ('class="todo"',)

PAD = '  '


def tag_name(tag):
    m = re.match(r'</?\s*([a-zA-Z][\w:-]*)', tag)
    return m.group(1).lower() if m else ''


def parse(doc):
    """(name, source, children); leaves are ('#text'|'#decl'|'#raw', src, [])."""
    root = ('#root', '', [])
    stack = [root]
    i, n = 0, len(doc)
    while i < n:
        j = doc.find('<', i)
        if j < 0:
            stack[-1][2].append(('#text', doc[i:], []))
            break
        if j > i:
            stack[-1][2].append(('#text', doc[i:j], []))
        if doc.startswith('<!--', j):
            # a comment ends at "-->", not at the first ">": the maintainer
            # note at the head of the page quotes real tags inside itself, and
            # scanning to the first ">" would spill the rest of the comment
            # into the document as markup.
            end = doc.find('-->', j + 4)
            end = n if end < 0 else end + 3
            stack[-1][2].append(('#decl', doc[j:end], []))
            i = end
            continue
        k = doc.find('>', j)
        if k < 0:
            stack[-1][2].append(('#text', doc[j:], []))
            break
        tag, i = doc[j:k + 1], k + 1
        name = tag_name(tag)
        if tag.startswith('<!'):
            stack[-1][2].append(('#decl', tag, []))
        elif tag.startswith('</'):
            for d in range(len(stack) - 1, 0, -1):
                if stack[d][0] == name:
                    del stack[d:]
                    break
        else:
            node = (name, tag, [])
            stack[-1][2].append(node)
            if name in RAW:
                # <script> holds "i<heads.length": never scan it for tags
                end = doc.find('</' + name, i)
                end = n if end < 0 else end
                node[2].append(('#raw', doc[i:end], []))
                i = end
            elif name not in VOID and not tag.endswith('/>'):
                stack.append(node)
    return root


def source_of(node):
    """The node's markup, unchanged."""
    name, src, kids = node
    if name.startswith('#') or name in VOID:
        return src
    return src + ''.join(source_of(k) for k in kids) + f'</{name}>'


XREF = re.compile(
    r'(?P<fig>Fig(?:ure)?\.?\s*(?P<fign>\d+))'
    r'|(?P<sec>(?:Sect|Section)s?\.?\s*(?P<secn>\d+(?:\.\d+)?)'
    r'(?:(?P<tail>\s*(?:to|and|through|[-–])\s*)(?P<secn2>\d+(?:\.\d+)?))?)'
    r'|(?P<ref>\[(?P<refn>\d+)\])')


def linkify(root, sections, fig_ids, ref_ids):
    """Turn "Fig.3", "Sect. 6" and "[1]" in running text into real links.

    The numbers are typed by hand in the Markdown, so they are matched in the
    text and resolved against the ids the headings, figures and reference
    items already carry. A number with no target is left alone rather than
    pointed somewhere wrong.

    Only #text nodes are rewritten. That matters: every figure's alt attribute
    also contains "Fig.N", and a regex run over the HTML string instead of the
    parsed tree would inject an <a> inside those attributes.
    """
    hits = [0]

    def link(anchor, label):
        hits[0] += 1
        return f'<a class="xref" href="#{anchor}">{label}</a>'

    def sub(m):
        whole = m.group(0)
        if m.group('fig'):
            return (link(f'fig-{m.group("fign")}', whole)
                    if f'fig-{m.group("fign")}' in fig_ids else whole)
        if m.group('ref'):
            return (link(f'ref-{m.group("refn")}', whole)
                    if f'ref-{m.group("refn")}' in ref_ids else whole)
        first, second = m.group('secn'), m.group('secn2')
        if second is None:
            # "Sect. 6" reads as one thing: link the whole phrase
            return link(sections[first], whole) if first in sections else whole
        # "Sections 5 to 7" points at two places: link each number
        if first not in sections or second not in sections:
            return whole
        head = whole[:m.start('secn') - m.start()]
        return (head + link(sections[first], first) + m.group('tail')
                + link(sections[second], second))

    def walk(node, banned):
        name, src, kids = node
        if name == '#text':
            return node if banned else ('#text', XREF.sub(sub, src), [])
        blocked = (banned or name in NO_XREF
                   or any(mk in src for mk in NO_XREF_MARKERS))
        node[2][:] = [walk(k, blocked) for k in kids]
        return node

    walk(root, False)
    return hits[0]


def layout(root):
    """Re-lay the page as indented HTML, adding whitespace only where CSS
    throws it away again."""
    lines = []
    render_children(root[2], 0, lines)
    return '\n'.join(lines) + '\n'


def render_children(kids, depth, lines, one_per_line=False):
    run = []
    for k in kids:
        if k[0] in BLOCK or one_per_line:
            if run:
                flush(run, depth, lines)
                run = []
            render(k, depth, lines)
        else:
            run.append(k)
    if run:
        flush(run, depth, lines)


def flush(run, depth, lines):
    text = ''.join(source_of(k) for k in run).strip()
    if text:
        lines.append(PAD * depth + text)


def render(node, depth, lines):
    name, src, kids = node
    ind = PAD * depth
    if name.startswith('#'):
        text = src if name == '#raw' else src.strip()
        if text.strip():
            lines.append(ind + text)
        return
    if name in RAW:
        lines.append(ind + src + ''.join(k[1] for k in kids) + f'</{name}>')
        return
    if name in VOID:
        lines.append(ind + src)
        return
    close = f'</{name}>'
    split = any(k[0] in BLOCK for k in kids)
    forced = any(marker in src for marker in ONE_PER_LINE)
    if split or forced:
        lines.append(ind + src)
        render_children(kids, depth + 1, lines, one_per_line=forced)
        lines.append(ind + close)
    else:
        lines.append(ind + src
                     + ''.join(source_of(k) for k in kids) + close)


def slug(text):
    """The heading id rule the published page already uses.

    Verified against all 20 published anchors, including the awkward ones:
    "8.1  _a_Grafi" -> "8-1-a-grafi" (the underscore is non-alphanumeric here,
    and the double space collapses with it) and "10. Contacts &amp; bug
    reports" -> "10-contacts-bug-reports".
    """
    plain = html.unescape(re.sub(r'<[^>]+>', '', text))
    return re.sub(r'[^a-z0-9]+', '-', plain.lower()).strip('-') or 'section'
