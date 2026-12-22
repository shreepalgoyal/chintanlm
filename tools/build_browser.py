"""Build the single-file browser app: index.html at the repo root.

Concatenates the ES modules in js/ (stripping import/export syntax),
inlines css/style.css, and embeds the starter weights
(model/weights.q8.json) as base64 int8. The result is one self-contained
HTML file you can open by double-clicking, serve with any static host
(e.g. GitHub Pages), or send to a phone -- no build tools, no server,
no dependencies. This is the file the browser app ships as.

Usage:
    python3 tools/build_browser.py           # write index.html
    python3 tools/build_browser.py --check   # CI: verify index.html is up to date
    python3 -m http.server 8000              # optional, to serve it locally
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ["tensor.js", "tokenizer.js", "model.js", "train.js", "samples.js", "benchmarks.js", "app.js"]


def bundle_module(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    # Remove ES import statements (single or multi-line, named imports only --
    # modules are concatenated in dependency order so names are in scope).
    src = re.sub(r"import\s*\{[^}]*\}\s*from\s*'[^']+';", "", src, flags=re.S)
    src = re.sub(r'import\s*\{[^}]*\}\s*from\s*"[^"]+";', "", src, flags=re.S)
    # Strip leading `export ` from declarations.
    src = re.sub(r"^export\s+", "", src, flags=re.M)
    header = f"\n/* ===================== {path.name} ===================== */\n"
    return header + src


def embedded_weights() -> str | None:
    path = ROOT / "model" / "weights.q8.json"
    if not path.exists():
        print("warning: model/weights.q8.json not found -- building without starter weights")
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = bytearray()
    manifest = []
    for name, entry in payload["tensors"].items():
        data = entry["data"]
        manifest.append({
            "name": name,
            "shape": entry["shape"],
            "scale": entry["scale"],
            "offset": len(raw),
            "length": len(data),
        })
        raw.extend(v & 0xFF for v in data)
    emb = {
        "format": payload.get("format", "chintan-q8-v1"),
        "assistant_name": payload.get("assistant_name"),
        "config": payload["config"],
        "tokenizer": payload["tokenizer"],
        "manifest": manifest,
        "b64": base64.b64encode(bytes(raw)).decode("ascii"),
    }
    return "globalThis.__CHINTAN_EMBEDDED__ = " + json.dumps(emb) + ";\n"


def build_html() -> tuple[str, bool]:
    """Return (html, weights_embedded) for the single-file app."""
    template = (ROOT / "tools" / "template.html").read_text(encoding="utf-8")
    css = (ROOT / "css" / "style.css").read_text(encoding="utf-8")

    parts = []
    for name in MODULES:
        parts.append(bundle_module(ROOT / "js" / name))
        # The embedded weights must land after the library modules are
        # defined but the app code uses globalThis lookup at runtime, so
        # appending right before app.js is equivalent -- simpler: inject
        # just before the app section below.
    bundle = "".join(parts)
    app_marker = "/* ===================== app.js ===================== */"
    emb = embedded_weights()
    if emb:
        bundle = bundle.replace(app_marker, emb + app_marker, 1)

    html = template.replace("/*__CSS__*/", css).replace("/*__BUNDLE__*/", bundle)
    return html, emb is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify index.html matches the sources; write nothing")
    args = ap.parse_args()

    html, has_weights = build_html()
    out = ROOT / "index.html"

    if args.check:
        if not out.exists():
            print("STALE: index.html is missing -- run: python3 tools/build_browser.py")
            return 1
        if out.read_text(encoding="utf-8") != html:
            print("STALE: index.html does not match js/ + css/ + tools/template.html + weights")
            print("       rebuild with: python3 tools/build_browser.py")
            return 1
        print(f"OK: index.html is up to date ({out.stat().st_size/1e6:.2f} MB, "
              f"weights embedded: {has_weights})")
        return 0

    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB, weights embedded: {has_weights})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
