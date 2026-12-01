"""Assemble the one-page website (a single HTML file that needs no internet connection).

    python value_mpc/export_page_data.py        # runs/page_data.json
    python value_mpc/build_page.py              # value_mpc/site/public/index.html

Parts in site/: template.html (frame and style), body.html (text and layout), page.js (charts and
the interactive map). The numbers shown come from runs/page_data.json.

site/public/ holds what is published and nothing else: GitHub Pages serves that folder
(.github/workflows/pages.yml), so index.html is committed although it is generated.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, RUNS


def main():
    site = HERE / "site"
    page = (site / "template.html").read_text(encoding="utf-8")
    page = page.replace("<!--__BODY__-->", (site / "body.html").read_text(encoding="utf-8"))
    page = page.replace("/*__JS__*/", (site / "page.js").read_text(encoding="utf-8"))
    page = page.replace("/*__DATA__*/null", (RUNS / "page_data.json").read_text(encoding="utf-8").replace("</", "<\\/"))
    out = site / "public" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
