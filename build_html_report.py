#!/usr/bin/env python3
"""Render the existing Markdown report as one HTML file with embedded figures.

Uses markdown-it-py already present in the supplied Python environment.
No simulations, package installation, external fonts, or network requests.
"""
import argparse
import base64
import html
import mimetypes
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt


STYLE = """
:root { color-scheme: light; --ink: #172b3a; --muted: #546773;
        --accent: #006a78; --line: #d9e3e8; }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; color: var(--ink); background: #f2f6f8;
       font: 16px/1.65 system-ui, -apple-system, 'Segoe UI', sans-serif; }
header, main, footer { max-width: 1240px; margin: auto; }
header { padding: 48px 44px 22px; }
.eyebrow { color: var(--accent); text-transform: uppercase; font-size: 12px;
           font-weight: 700; letter-spacing: .14em; margin: 0 0 8px; }
header p:last-child { color: var(--muted); max-width: 850px; }
nav { display: flex; flex-wrap: wrap; gap: 8px 20px; padding: 12px 0; }
nav a { font-size: 14px; font-weight: 600; }
main { background: white; border: 1px solid var(--line); border-radius: 14px;
       padding: 32px 44px; box-shadow: 0 8px 32px #183c4d08; }
h1 { font-size: clamp(28px, 4vw, 40px); line-height: 1.15; letter-spacing: -.025em; }
h2 { margin: 48px 0 16px; padding-top: 12px; border-top: 1px solid var(--line);
     font-size: 25px; scroll-margin-top: 20px; }
p { margin: 0 0 18px; }
li { margin: 7px 0; }
a { color: var(--accent); text-underline-offset: 3px; overflow-wrap: anywhere; }
a:hover { color: #003d47; }
a:focus-visible, button:focus-visible { outline: 3px solid #e9ac36; outline-offset: 3px; }
.table-scroll { overflow-x: auto; margin: 26px 0; border: 1px solid var(--line); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 14px; line-height: 1.5; min-width: 860px; }
th { background: #e9f2f5; text-align: left; color: #214957; }
td, th { padding: 12px 14px; border-bottom: 1px solid var(--line); vertical-align: top; }
tbody tr:nth-child(even) { background: #f7fafb; }
tbody tr:nth-child(2) { background: #eaf7f1; }
tbody tr:last-child td { border-bottom: 0; }
code { background: #edf3f5; border-radius: 4px; padding: .12em .3em; font-size: .9em; }
pre { background: #172b3a; color: #edf6f8; padding: 22px; border-radius: 8px;
      overflow-x: auto; line-height: 1.55; font-size: 13px; }
pre code { background: none; padding: 0; color: inherit; }
figure { margin: 32px 0 42px; scroll-margin-top: 20px; }
.figure-button { display: block; padding: 0; width: 100%; cursor: zoom-in;
                 border: 1px solid var(--line); border-radius: 8px; background: white; overflow: hidden; }
figure img { display: block; width: 100%; height: auto; }
figcaption { color: var(--muted); font-size: 14px; padding: 10px 2px 0; line-height: 1.6; }
.figure-title { color: var(--ink); font-weight: 650; }
.note { padding: 14px 18px; border-left: 4px solid var(--accent); background: #edf6f7; }
footer { color: var(--muted); font-size: 13px; padding: 22px 44px 40px; }
dialog { border: 0; border-radius: 10px; padding: 14px; width: 96vw; max-width: 96vw;
         height: 94vh; max-height: 94vh; }
dialog::backdrop { background: #0b1c29d9; }
.zoom-toolbar { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 0 0 10px; }
.zoom-toolbar button { cursor: pointer; font: inherit; padding: 5px 14px; }
.zoom-scroll { overflow: auto; height: calc(100% - 50px); }
.zoom-scroll img { display: block; max-width: none; }
@media(max-width: 700px) {
 header { padding: 28px 20px 12px; } main { padding: 20px; border-radius: 0; }
 footer { padding: 18px 20px; } h2 { font-size: 22px; }
}
@media print {
 body { background: white; font-size: 10pt; } header { padding: 0; }
 main { padding: 0; border: 0; box-shadow: none; } nav, dialog { display: none; }
 h2 { break-after: avoid; } figure { break-inside: avoid; }
 .table-scroll { overflow: visible; } table { min-width: 0; font-size: 8pt; }
 pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f3f5f6; color: #172b3a; }
 pre code { color: #172b3a; } footer { padding: 14px 0; }
}
"""

SCRIPT = """
const viewer = document.getElementById('figure-viewer');
const fullImage = document.getElementById('full-image');
document.querySelectorAll('.figure-button').forEach(button => {
  button.addEventListener('click', () => {
    const image = button.querySelector('img');
    fullImage.src = image.src;
    fullImage.alt = image.alt;
    document.getElementById('viewer-title').textContent = image.alt;
    viewer.showModal();
    document.querySelector('.zoom-scroll').scrollTo(0, 0);
  });
});
document.getElementById('close-viewer').addEventListener('click', () => viewer.close());
viewer.addEventListener('click', event => { if (event.target === viewer) viewer.close(); });
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--source", type=Path, default=root/"results"/"REPORT.md")
    parser.add_argument("--output", type=Path, default=root/"results"/"REPORT.html")
    args = parser.parse_args()
    source = args.source.resolve()
    markdown = source.read_text()
    renderer = MarkdownIt("commonmark", {"html": False}).enable("table")
    figures, figure_ids, assets = [], {}, {}

    def local_path(href):
        parsed = urlsplit(href)
        if parsed.scheme or parsed.netloc or not parsed.path:
            return None
        path = (source.parent/unquote(parsed.path)).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Linked asset is outside this project: {href}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing report asset: {path}")
        return path

    def data_url(path):
        if path not in assets:
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            assets[path] = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        return assets[path]

    # Existing PNG links become inline figures. Other local files become
    # downloadable attachments, keeping the report portable as one file.
    for token in renderer.parse(markdown):
        if token.type != "inline":
            continue
        children = token.children or []
        for i, child in enumerate(children):
            if child.type != "link_open":
                continue
            href = child.attrGet("href")
            path = local_path(href)
            if path is not None and path.suffix.lower() == ".png" and path not in figure_ids:
                label = []
                for following in children[i+1:]:
                    if following.type == "link_close":
                        break
                    label.append(following.content)
                identifier = f"figure-{len(figures)+1}"
                figure_ids[path] = identifier
                figures.append((path, identifier, "".join(label)))

    default_link = renderer.renderer.rules.get("link_open", renderer.renderer.renderToken)

    def link_open(tokens, index, options, env):
        token = tokens[index]
        path = local_path(token.attrGet("href"))
        if path is not None:
            token.attrSet("href", f"#{figure_ids[path]}" if path in figure_ids else data_url(path))
            if path not in figure_ids:
                token.attrSet("download", path.name)
        else:
            token.attrSet("rel", "noopener noreferrer")
        return default_link(tokens, index, options, env)

    renderer.renderer.rules["link_open"] = link_open
    marker = "REPORT_EMBEDDED_FIGURES"
    if "## Recommended files" in markdown:
        markdown = markdown.replace("## Recommended files", f"## Figures\n\n{marker}\n\n## Recommended files", 1)
    else:
        markdown += f"\n\n## Figures\n\n{marker}\n"
    body = renderer.render(markdown)
    body = body.replace("<table>", '<div class="table-scroll"><table>').replace("</table>", "</table></div>")
    descriptions = {
        "density_comparison.png": "Fixed color scales compare the mask, mean-subtracted diffraction, center structure factor, and pair correlations. The 30% row uses the longer run; the other rows use the original sweep.",
        "optics.png": "The 30% example: phase amplitude, raw and mean-subtracted FFT power, center structure factor, radial diffraction, and linear amplitude autocovariance.",
        "statistics.png": "The 30% example: pair correlation, Ripley L, nearest neighbors, window-count fluctuations, sixfold order, displacement, and move acceptance. Reference envelopes are descriptive.",
    }
    gallery = []
    for number, (path, identifier, label) in enumerate(figures, 1):
        caption = descriptions.get(path.name, label)
        gallery.append(f'<figure id="{identifier}"><button type="button" class="figure-button" '
                       f'aria-label="Enlarge {html.escape(label, quote=True)}">'
                       f'<img src="{data_url(path)}" alt="{html.escape(label, quote=True)}" loading="lazy">'
                       f'</button><figcaption><span class="figure-title">Figure {number}.</span> '
                       f'{html.escape(caption)} Click to inspect at full resolution.</figcaption></figure>')
    body = body.replace(f"<p>{marker}</p>", "\n".join(gallery))
    # Generate a short table of contents with unique heading anchors.
    navigation = []
    def heading(match):
        title = match.group(1)
        slug = re.sub(r"[^a-z0-9]+", "-", html.unescape(re.sub(r"<[^>]+>", "", title)).lower()).strip("-")
        navigation.append(f'<a href="#{slug}">{title}</a>')
        return f'<h2 id="{slug}">{title}</h2>'
    body = re.sub(r"<h2>(.*?)</h2>", heading, body)
    document = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Random circular-hole X-ray phase-modulator design, diffraction figures, correlation diagnostics, and validation.">
<title>X-ray modulator — reference design report</title><style>{STYLE}</style></head>
<body><header><p class="eyebrow">X-ray phase modulator · numerical design report</p>
<p>300 nm holes · 450 nm minimum center spacing · 10 × 10 µm aperture · 10 nm pixels</p>
<nav aria-label="Report sections">{"".join(navigation)}</nav></header>
<main>{body}</main>
<footer>All figures and linked data files are embedded. The report can be read offline.
Local file links download the attached source data; external references require an internet connection.</footer>
<dialog id="figure-viewer" aria-labelledby="viewer-title"><div class="zoom-toolbar">
<span id="viewer-title"></span><button id="close-viewer" type="button">Close</button></div>
<div class="zoom-scroll"><img id="full-image" alt=""></div></dialog>
<script>{SCRIPT}</script></body></html>'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8")
    print(f"Saved {args.output.resolve()} ({args.output.stat().st_size/1024**2:.2f} MiB; {len(figures)} embedded figures)")


if __name__ == "__main__":
    main()
