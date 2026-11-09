# Editing the VISIR-2 user manual

The manual is written here, one Markdown file per section. To change it:

1. edit a `.md` file in this folder;
2. run the build;
3. open the page to check it;
4. commit the `.md` **and** the regenerated `.html`.

```
conda activate visir-venv
python Docs/Manual/src/build_manual.py          # rebuild the page
open Docs/Manual/VISIR-2_userManual.html    # just double-click it
```

`python Docs/Manual/src/build_manual.py --check` answers "is the published page up
to date with these sources?" — it exits 0 for yes, 1 for no, and writes
nothing.

**Never edit `VISIR-2_userManual.html`.** It is generated, and the next build
overwrites whatever you put there.

| What | Where |
|---|---|
| the prose | `source/*.md` — this folder |
| which sections, in which order | `source/manifest.txt` |
| title, authors, date | the `---` block at the top of `source/00-front.md` |
| colours, fonts, layout | `../assets/manual.css` |
| copy buttons, sidebar highlighting | `../assets/manual-nav.js`, `../assets/manual-copy.js` |
| the page frame and the sidebar | `../src/page_shell.html` |
| the generator itself | `../src/*.py` |
| figures | `../images/` |

Ordinary text just works. **Wrap your lines wherever you like** — a single
newline inside a paragraph is only a space, so keep lines short and the
`git diff`s stay readable. The generated page still puts each paragraph on one
line.

## Everyday things

| You want | You type |
|---|---|
| a section | `## 7. Quick run` |
| a subsection | `### 9.4 _d_Tracce` |
| a file, folder or parameter name | `` `visir-venv.yaml` `` |
| **a command with a copy button** | ``$`conda env create -f visir-venv.yaml` `` |
| bold, italic | `**bold**`, `*italic*` |
| a link | `[GEBCO](https://www.gebco.net/)` |
| a bare URL as a link | `<https://doi.org/10.5281/zenodo.8233874>` |
| an e-mail address | `<gianandrea.mannarini@cmcc.it>` |

The `$` in front of a command is the shell prompt you are used to. Plain
backticks stay inert — use them for names you are not meant to run.

## Point at a figure, a section or a paper

Just write it in the sentence. The build turns it into a link:

    ...as shown in Fig.3.          ...see Sect. 6.
    ...described in [1]...         ...focus on Sections 5 to 7.

**Never write the `<a href="#...">` yourself.** Links are also deliberately
*not* added inside headings, figure captions, command blocks or
`[TO UPDATE]` notes, so a caption saying "Fig.4" does not link to itself.

## Lists

The marker you type at the top level is the marker you get; the nested ones
follow on their own.

    - bathymetry                     ->  a bullet, at any depth

    1. First step                    ->  1.  2.  3.
    2. Second step

    1) Provide a LUT                 ->  1)  then a)  then i)
       1) If sailboat
          1) Vw [wind velocity in knots]

Numbers renumber themselves, so you can insert a step anywhere. To continue an
item with a second paragraph, leave a blank line and indent by three spaces:

    2. Execute:

       i) Duplicate the template file in `__namelist/_a_Grafi`

## A command block

Each line gets its own copy button, plus a "Copy all" for the block.

    ```
    pytest -m "not integration"   # unit tests + routing graphs (799 cases, ~1 minute)
    pytest -m integration         # Validazioni benchmarks (~20 minutes)
    ```

No language name after the ```` ``` ```` — the page is not syntax-highlighted
and adding a name will not help.

## A figure

    ```figure
    number: 5
    image: images/fig5-campi-console.png
    alt: Fig.5 - _b_Campi console output during execution
    caption: _b_Campi console output during execution.
    width: 97.6%
    aspect: 1880 / 724        # optional: crop to this shape
    focus: 50% 100%           # optional: which part of the image to show
    ```

- `number` gives the figure its `fig-5` anchor and its bold **Fig.5** label —
  you never retype the label in the caption.
- `width` is the figure's share of the text column. These values came from the
  original Word layout; round them however you like.
- `aspect` and `focus` crop the image. Leave both out unless you need a crop.
- To replace a screenshot, overwrite the file in `../images/` and change
  nothing here.

## A "still to be done" note

Start the paragraph with `[TO UPDATE]` and it becomes a highlighted box:

    [TO UPDATE] Fig.4 (_a_Grafi console output) is a screenshot and could not
    be regenerated automatically. Please re-run the module and replace the
    image.

Delete the whole paragraph once the work is done. None are open at present.

## A footnote

Reference it where it belongs and define it in `99-notes.md`:

    ...installing the virtual environment[^applesilicon], via:

    [^applesilicon]: For installation on Apple Silicon processors, see
        <https://github.com/conda/conda/issues/12206#issuecomment-1368982024>

The name in the brackets is yours to choose; the printed number comes from the
order the footnotes are first referenced in, starting at **1**. Renumbering
them retires the `#fn-N` anchors, so see `src/anchors.txt` before you do.

## Three special blocks

    ```columns                  a headerless two-column credit table (11.1)
    *Mario Leonardo Salinas*  | *Lorenzo Carelli* (v1-v2 releases)
    M. Sc. Computer Science   | M. Sc. Environmental Engineering
    ```

    ```centred                  centred lines (11.1, under "supervision by")
    *Gianandrea Mannarini*
    PhD in Physics
    ```

    ```address                  a postal address, tight lines (11.2)
    Gianandrea Mannarini
    <gianandrea.mannarini@cmcc.it>
    via Marco Biagi 5
    73100 Lecce
    ```

One line in, one line out. Cell and line contents are ordinary Markdown.

## Adding or removing a section

Write `12-whatever.md` starting with a `## 12. Whatever` heading, add one line
to `manifest.txt`, rebuild. The sidebar and the table of contents follow
automatically — that is the point of the build. A `.md` file that is not in
the manifest is an error, so nothing can be silently left out.

## Six things that will bite you

1. **`<something>` in ordinary text disappears** — the browser reads it as a
   tag. Write `\<namelist\>`, or `` `<namelist>` `` if a code pill is wanted.
2. **A paragraph starting with a number and a dot becomes a list.** Write
   `10\. ` if you really meant a paragraph.
3. **Never write a line like `[1]: https://...`** — Markdown reads it as a
   link definition and every `[1]` citation in the manual silently points
   there instead of at the reference list.
4. **Do not reorder `12-references.md`.** The `ref-1 … ref-4` anchors are
   positional, and `[1]` is cited three times in the text. Append at the end.
5. **Do not renumber or rename a heading casually.** Its anchor is derived
   from its text, so `## 10.` → `## 11.` breaks every outside link to it. Keep
   the old anchor by pinning it:
   `## 11. Contacts & bug reports {#10-contacts-bug-reports}`. The build
   refuses to publish if an anchor listed in `../src/anchors.txt`
   disappears.
6. **Raw HTML is allowed but is a last resort.** It is used twice: in
   `06-structure.md`, for the three adjacent `<code>` pills in the module
   list — written as Markdown the backtick runs would merge into one pill —
   and in `11-contacts.md`, for the `mailto:` link inside a ```centred block.

## Things you never type

The sidebar, the table of contents, the "↑ top" pills, the `#` anchors beside
headings, the heading ids, the list markers, the `Fig.N` labels, the "Notes"
section, and every `Fig.N` / `Sect.N` / `[N]` link are all generated. If one of
them is wrong, the fix is in `../src/build_manual.py`, not here.

## Where everything lives

```
Docs/Manual/
  VISIR-2_userManual.html   the page. GENERATED - never edit it
  source/                   <- you are here: the prose, one file per section
  assets/                   the stylesheet and the two scripts
  images/                   the figures
  src/                      the generator: build_manual.py and friends
```

Only `source/`, `assets/` and `images/` are meant to be edited by hand.

## About the other files in `Docs/Manual/`

The Word and PDF versions of the manual have both been retired: these Markdown
files are the single source, and the HTML page is the manual.

If you ever need a PDF, open the HTML and print to PDF — the page carries print
styles that drop the sidebar and the copy buttons, so it prints cleanly.
