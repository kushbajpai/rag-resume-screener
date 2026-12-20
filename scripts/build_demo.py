"""Build the single-file browser demo (demo/index.html) from the template + app data.
Run: python scripts/build_demo.py"""
import json
from pathlib import Path

from app.skills.taxonomy import TAXONOMY

ROOT = Path(__file__).resolve().parents[1]


def js(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


samples = [{"filename": p.name, "text": p.read_text(encoding="utf-8")} for p in sorted((ROOT / "data/samples/resumes").glob("*.txt"))]
jds = {p.stem: p.read_text(encoding="utf-8") for p in sorted((ROOT / "data/samples/jds").glob("*.txt"))}
html = (ROOT / "demo/template.html").read_text(encoding="utf-8")
html = (html.replace("__CSS__", (ROOT / "web/styles.css").read_text(encoding="utf-8"))
        .replace("__TAXONOMY__", js(TAXONOMY)).replace("__SAMPLES__", js(samples)).replace("__JDS__", js(jds)))
(ROOT / "demo/index.html").write_text(html, encoding="utf-8")
print("wrote demo/index.html", len(html) // 1024, "KB")
