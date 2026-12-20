"""Ablation: run every retriever mode over 5 JDs x 30 labelled resumes and write eval/results.md.
Usage: python -m eval.run"""
import json
import statistics
import time
from pathlib import Path

from app.pipeline import Pipeline
from app.retrieval.factory import MODES
from eval.metrics import mrr, ndcg_at_k, precision_at_k

ROOT = Path(__file__).resolve().parents[1]


def main() -> str:
    lab = json.loads((ROOT / "eval/labels.json").read_text(encoding="utf-8"))["labels"]
    p = Pipeline()
    for f in sorted((ROOT / "data/samples/resumes").glob("*.txt")):
        p.add_resume(f.name, f.read_bytes())
    jds = {f.stem: f.read_text(encoding="utf-8") for f in (ROOT / "data/samples/jds").glob("*.txt")}
    rows = []
    for mode, cfg in MODES.items():
        p.screen(next(iter(jds.values())), mode)  # warm-up (model load) excluded from latency
        m = {"p5": [], "ndcg": [], "mrr": [], "ms": []}
        for role, jd in jds.items():
            t = time.perf_counter()
            _, res = p.screen(jd, mode, top_k=30)
            m["ms"].append((time.perf_counter() - t) * 1000)
            rels = [lab[role][p.resumes[c.resume_id].filename] for c in res]
            m["p5"].append(precision_at_k(rels, 5)); m["ndcg"].append(ndcg_at_k(rels, 10)); m["mrr"].append(mrr(rels))
        rows.append((cfg["label"], *(statistics.mean(m[k]) for k in ("p5", "ndcg", "mrr", "ms"))))
        print(rows[-1])
    out = ["| Retriever | P@5 | nDCG@10 | MRR | ms/query |", "|---|---|---|---|---|"]
    out += [f"| {l} | {a:.2f} | {b:.2f} | {c:.2f} | {d:.0f} |" for l, a, b, c, d in rows]
    md = "\n".join(out)
    (ROOT / "eval/results.md").write_text("## Ablation (5 JDs x 30 synthetic resumes)\n\n" + md + "\n", encoding="utf-8")
    return md


if __name__ == "__main__":
    print(main())
