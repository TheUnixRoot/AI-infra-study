#!/usr/bin/env python3
"""Genera el temario del sitio y los PDF desde las fuentes Typst (fuente única).

Lo llama tools/build_site.py después de copiar el repo a build_src/. Lee docs/pdf/web.toml:

- [[pdf]]  : documento Typst -> PDF (los PDF ya no se versionan: siempre salen de las fuentes).
- [[page]] : fichero Typst -> página del sitio (exportación HTML nativa de Typst, `--features html`), escrita como
             Markdown en build_src/<out> con los encabezados en Markdown (índice lateral y anclas de MkDocs) y el resto
             como HTML tal cual. Los marcadores `#practica("ruta")` se sustituyen por el documento real de la práctica.
- [guard]  : control anti-divergencia. Falla si una página generada existe también como fichero versionado, o si queda
             Markdown de temario en `content_dirs` que no esté en `keep_markdown` (lista de lo pendiente de migrar).

Requiere el binario `typst` (versión fijada en web.toml; variable TYPST para otra ruta).
"""
from __future__ import annotations

import html as htmllib
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

MANIFEST = "docs/pdf/web.toml"
HEADING = re.compile(r'<h([1-6])(?: id="([^"]*)")?>(.*?)</h\1>', re.S)
PRACTICA = re.compile(r'<div class="typst-practica" data-src="([^"]+)">.*?</div>', re.S)
MD_LINK = re.compile(r'(!?\[[^\]]*\]\()([^)\s]+)(\))')
GENERATED_NOTE = "<!-- GENERADO desde {src} por tools/typst_web.py: no edites este fichero, edita la fuente Typst. -->"


class TypstError(RuntimeError):
    pass


def typst_bin(manifest: dict) -> str:
    exe = os.environ.get("TYPST") or shutil.which("typst")
    if not exe:
        raise TypstError("no se encuentra `typst` (instala la versión de docs/pdf/web.toml o define TYPST)")
    want = manifest.get("typst", {}).get("version")
    got = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.split()
    if want and (len(got) < 2 or got[1] != want):
        print(f"[typst] AVISO: se esperaba typst {want} y hay {' '.join(got)}", file=sys.stderr)
    return exe


def compile_typst(exe: str, root: Path, src: str, out: Path, html: bool) -> None:
    cmd = [exe, "compile", "--root", str(root)]
    if html:
        cmd += ["--features", "html", "--format", "html"]
    cmd += [str(root / src), str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise TypstError(f"typst falló con {src}:\n{r.stderr}")
    noisy = [ln for ln in r.stderr.splitlines() if ln.startswith("warning:") and "html export is under active" not in ln]
    if noisy:
        print(f"[typst] {src}: " + "; ".join(sorted(set(noisy))), file=sys.stderr)


def rewrite_links(md: str, from_dir: str, to_dir: str) -> str:
    """Reescribe enlaces relativos de un Markdown que se incrusta en otra carpeta."""
    def fix(m: re.Match) -> str:
        url = m.group(2)
        if re.match(r"^(?:[a-z][a-z0-9+.-]*:|#|/)", url, re.I):
            return m.group(0)
        path, _, frag = url.partition("#")
        new = posixpath.relpath(posixpath.normpath(posixpath.join(from_dir, path)), to_dir) if path else ""
        return m.group(1) + new + (("#" + frag) if frag else "") + m.group(3)
    out, fence = [], False
    for line in md.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        out.append(line if fence else MD_LINK.sub(fix, line))
    return "\n".join(out)


def embed_practice(root: Path, path: str, page_dir: str, level: int) -> str:
    f = root / path
    if not f.is_file():
        raise TypstError(f"#practica(\"{path}\"): el fichero no existe")
    md = f.read_text(encoding="utf-8")
    md = rewrite_links(md, posixpath.dirname(path), page_dir)
    shift = "#" * level   # los encabezados del README cuelgan del nivel actual de la página
    lines, fence = [], False
    for line in md.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        lines.append(shift + line if not fence and re.match(r"^#{1,5} ", line) else line)
    url = f"https://github.com/TheUnixRoot/AI-infra-study/blob/main/{path}"
    head = f'!!! example "Práctica · `{path}`"\n    Documento real del laboratorio, incrustado desde el repositorio ([ver fuente]({url})).\n'
    return "\n\n" + head + "\n" + "\n".join(lines) + "\n\n"


def raw(chunk: str) -> str:
    chunk = chunk.strip()
    return f'\n\n<div class="typst-content" markdown="0">\n{chunk}\n</div>\n\n' if chunk else ""


def html_to_markdown(html: str, root: Path, out_rel: str, src: str) -> tuple[str, str]:
    head = html[: html.find("<body")]
    styles = "\n".join(re.findall(r"<style>(.*?)</style>", head, re.S))
    body = html[html.find("<body") :]
    body = body[body.find(">") + 1 : body.rfind("</body>")]
    body = re.sub(r'<nav role="doc-toc">.*?</nav>', "", body, flags=re.S)
    page_dir = posixpath.dirname(out_rel)
    parts, pos, level = [GENERATED_NOTE.format(src=src)], 0, 1
    for m in HEADING.finditer(body):
        parts.append(_chunk(body[pos : m.start()], root, page_dir, level))
        n = max(1, int(m.group(1)) - 1)          # Typst emite `=` como <h2>: en la página es el título (#)
        level = n
        text = m.group(3).replace("*", "&#42;").replace("_", "&#95;").replace("\n", " ").strip()
        anchor = f" {{#{m.group(2)}}}" if m.group(2) else ""
        parts.append(f"\n\n{'#' * n} {text}{anchor}\n\n")
        pos = m.end()
    parts.append(_chunk(body[pos:], root, page_dir, level))
    return "".join(parts).strip() + "\n", styles


def _chunk(chunk: str, root: Path, page_dir: str, level: int) -> str:
    out, pos = [], 0
    for m in PRACTICA.finditer(chunk):
        out.append(raw(chunk[pos : m.start()]))
        out.append(embed_practice(root, htmllib.unescape(m.group(1)), page_dir, level))
        pos = m.end()
    out.append(raw(chunk[pos:]))
    return "".join(out)


def tracked_files(root: Path) -> set[str]:
    return set(subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines())


def guard(manifest: dict, repo: Path) -> None:
    tracked = tracked_files(repo)
    errors = [f"{p['out']} está versionado pero se genera desde {p['src']}: bórralo y edita la fuente Typst"
              for p in manifest.get("page", []) if p["out"] in tracked]
    g = manifest.get("guard", {})
    keep = set(g.get("keep_markdown", [])) | set(g.get("app_pages", []))
    for d in g.get("content_dirs", []):
        for f in sorted(tracked):
            if (f == d or f.startswith(d.rstrip("/") + "/")) and f.endswith(".md") and f not in keep:
                errors.append(f"{f}: temario en Markdown fuera de Typst (muévelo a docs/pdf y añádelo a web.toml)")
    for f in manifest.get("guard", {}).get("keep_markdown", []):
        if f not in tracked:
            errors.append(f"web.toml keep_markdown: {f} ya no existe (quítalo de la lista)")
    if errors:
        raise TypstError("control anti-divergencia Typst:\n  - " + "\n  - ".join(errors))


def build(repo: Path, src: Path) -> None:
    manifest = tomllib.loads((repo / MANIFEST).read_text(encoding="utf-8"))
    guard(manifest, repo)
    exe = typst_bin(manifest)
    tmp = src / ".typst_web"
    tmp.mkdir(exist_ok=True)
    for pdf in manifest.get("pdf", []):
        out = src / pdf["out"]
        out.parent.mkdir(parents=True, exist_ok=True)
        compile_typst(exe, src, pdf["src"], out, html=False)
    styles = ""
    for i, page in enumerate(manifest.get("page", [])):
        wrapper = tmp / f"page_{i}.typ"
        wrapper.write_text(
            f'#import "/docs/pdf/theme.typ": *\n#show: web-setup\n#include "/{page["src"]}"\n', encoding="utf-8")
        html_out = tmp / f"page_{i}.html"
        compile_typst(exe, src, wrapper.relative_to(src).as_posix(), html_out, html=True)
        md, css = html_to_markdown(html_out.read_text(encoding="utf-8"), src, page["out"], page["src"])
        styles = styles or css
        dst = src / page["out"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(md, encoding="utf-8", newline="\n")
    css_out = src / "docs" / "stylesheets" / "typst-math.css"
    css_out.parent.mkdir(parents=True, exist_ok=True)
    css_out.write_text("/* Generado: estilos MathML de la exportación HTML de Typst. */\n" + styles, encoding="utf-8")
    shutil.rmtree(tmp)
    print(f"[typst] {len(manifest.get('pdf', []))} PDF y {len(manifest.get('page', []))} páginas generadas desde Typst")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    try:
        if "--guard" in sys.argv:
            guard(tomllib.loads((repo / MANIFEST).read_text(encoding="utf-8")), repo)
            print("[typst] control anti-divergencia OK")
        else:
            build(repo, repo / "build_src")
    except TypstError as e:
        sys.exit(str(e))
