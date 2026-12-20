"""How reliably does each local LLM produce *grounded* explanations?
Metric: guardrail pass rate (answer accepted) + latency, over the top-N candidates of a few JDs.
Usage: python -m eval.llm_eval llama3.1 phi3 [--jds ml_engineer,backend_engineer] [--top 3]
Writes eval/llm_results.md"""
import argparse
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from app.embeddings import embedder
from app.explain.explainer import explain
from app.llm.providers import OllamaClient
from app.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--jds", default="ml_engineer,backend_engineer")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    os.environ["LLM_PROVIDER"] = "none"  # rank/evidence without LLM; we call the LLM ourselves
    p = Pipeline()
    for f in sorted((ROOT / "data/samples/resumes").glob("*.txt")):
        p.add_resume(f.name, f.read_bytes())
    cases = []
    for jd_name in a.jds.split(","):
        job, res = p.screen((ROOT / f"data/samples/jds/{jd_name}.txt").read_text(encoding="utf-8"), "bm25", top_k=a.top)
        cases += [(job, c) for c in res]
    embedder.embed(["warm"])
    rows = []
    for model in a.models:
        os.environ["OLLAMA_MODEL"], os.environ["OLLAMA_TIMEOUT"] = model, "300"
        llm, ok, secs, why = OllamaClient(), 0, [], Counter()
        for job, c in cases:
            t = time.perf_counter()
            r = explain(job, c.model_copy(deep=True), llm, embedder.embed)
            secs.append(time.perf_counter() - t)
            if r.explanation_source.startswith("llm"):
                ok += 1
            else:
                why["error" if "error" in r.explanation_source else "guardrail"] += 1
                why.update("uncited" if "uncited" in n else "unsupported" if "support" in n else "other" for n in r.guardrail_notes[:1])
        rows.append((model, ok, len(cases), statistics.mean(secs), dict(why)))
        print(rows[-1], flush=True)
    out = ["| Model | Accepted (grounded) | Pass rate | s / explanation | Rejection reasons |", "|---|---|---|---|---|"]
    out += [f"| {m} | {ok}/{n} | {ok / n:.0%} | {s:.0f} | {', '.join(f'{k}:{v}' for k, v in w.items()) or '-'} |" for m, ok, n, s, w in rows]
    (ROOT / "eval/llm_results.md").write_text(f"## Local-LLM grounding pass rate ({len(cases)} explanations/model, CPU)\n\n" + "\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
