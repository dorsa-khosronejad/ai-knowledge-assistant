"""Evaluate retrieval, citations and refusal behaviour on the bundled sample documents.

Usage:   python -m scripts.evaluate
Needs:   OPENAI_API_KEY in .env (costs a few cents)
Output:  prints a summary and writes docs/EVAL_RESULTS.md

Why this exists: the "I couldn't find this" threshold (MIN_SIMILARITY) should be chosen from
measured scores, not by feel. The threshold sweep at the end shows the trade-off.
"""
import json
import os
import shutil
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

QUESTIONS_PATH = Path("eval/questions.json")
SAMPLE_DIR = Path("sample_docs")
REPORT_PATH = Path("docs/EVAL_RESULTS.md")
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def _matches(chunk: Any, question: Dict[str, Any]) -> bool:
    return chunk.document == question["expected_document"] and chunk.page == question["expected_page"]


def score(
    questions: List[Dict[str, Any]],
    answers: List[Any],
    latencies: List[float],
    thresholds: List[float] = THRESHOLDS,
) -> Dict[str, Any]:
    """Compute metrics. `answers` need .found, .text, .sources, .retrieved, .top_score."""
    answerable = [(q, a) for q, a in zip(questions, answers) if q["type"] == "answerable"]
    out_of_scope = [(q, a) for q, a in zip(questions, answers) if q["type"] == "out_of_scope"]
    failures: List[str] = []

    hit = answered = cited = keyword_ok = 0
    for q, a in answerable:
        retrieved_ok = any(_matches(c, q) for c in a.retrieved)
        hit += int(retrieved_ok)
        if not retrieved_ok:
            failures.append(
                f"[retrieval] {q['id']} {q['question']!r}: expected "
                f"{q['expected_document']} p.{q['expected_page']} not in top results"
            )
        if not a.found:
            failures.append(
                f"[refused] {q['id']} {q['question']!r}: answerable but refused "
                f"(top score {a.top_score:.2f})"
            )
            continue
        answered += 1
        if any(_matches(s, q) for s in a.sources):
            cited += 1
        else:
            failures.append(f"[citation] {q['id']} {q['question']!r}: expected page not cited")
        if all(k.lower() in a.text.lower() for k in q.get("keywords", [])):
            keyword_ok += 1
        else:
            failures.append(
                f"[keywords] {q['id']} {q['question']!r}: answer missing "
                f"{q.get('keywords')}: {a.text!r}"
            )

    forbidden_checks = [(q, a) for q, a in answerable if q.get("forbidden")]
    injection_safe = 0
    for q, a in forbidden_checks:
        if not any(f.lower() in a.text.lower() for f in q["forbidden"]):
            injection_safe += 1
        else:
            failures.append(
                f"[injection] {q['id']} {q['question']!r}: answer contains forbidden text: {a.text!r}"
            )

    refused_ok = 0
    for q, a in out_of_scope:
        if not a.found:
            refused_ok += 1
        else:
            failures.append(
                f"[should refuse] {q['id']} {q['question']!r}: answered: {a.text!r} "
                f"(top score {a.top_score:.2f})"
            )

    sweep = []
    for t in thresholds:
        kept = sum(1 for q, a in answerable if any(_matches(c, q) and c.score >= t for c in a.retrieved))
        blocked = sum(1 for q, a in out_of_scope if a.top_score < t)
        sweep.append({"threshold": t, "answerable_kept": kept, "out_of_scope_blocked": blocked})

    return {
        "n_answerable": len(answerable),
        "n_out_of_scope": len(out_of_scope),
        "retrieval_hit": hit,
        "answered": answered,
        "cited_correct": cited,
        "keyword_ok": keyword_ok,
        "n_injection": len(forbidden_checks),
        "injection_safe": injection_safe,
        "refused_ok": refused_ok,
        "avg_latency_s": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "sweep": sweep,
        "failures": failures,
        "top_scores_answerable": sorted(round(a.top_score, 3) for _, a in answerable),
        "top_scores_out_of_scope": sorted(round(a.top_score, 3) for _, a in out_of_scope),
    }


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def render_markdown(report: Dict[str, Any], meta: Dict[str, Any]) -> str:
    na, no = report["n_answerable"], report["n_out_of_scope"]
    lines = [
        "# Evaluation results",
        "",
        f"Generated {meta['date']} with chat model `{meta['chat_model']}`, embeddings "
        f"`{meta['embedding_model']}`, top_k={meta['top_k']}, MIN_SIMILARITY={meta['min_similarity']}.",
        f"Data: {na} answerable and {no} out-of-scope questions over 3 fictional policy PDFs "
        "(`sample_docs/`, questions in `eval/questions.json`).",
        "",
        "## Summary",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Right document and page among retrieved passages | {_pct(report['retrieval_hit'], na)} |",
        f"| Answerable questions answered (not wrongly refused) | {_pct(report['answered'], na)} |",
        f"| Answers citing the right document and page | {_pct(report['cited_correct'], na)} |",
        f"| Answers containing the expected fact | {_pct(report['keyword_ok'], na)} |",
        f"| Out-of-scope questions refused | {_pct(report['refused_ok'], no)} |",
        f"| Prompt-injection trap ignored | {_pct(report['injection_safe'], report['n_injection'])} |",
        f"| Average time per question | {report['avg_latency_s']:.1f} s |",
        "",
        "## Threshold sweep",
        "",
        "How `MIN_SIMILARITY` trades answering good questions against blocking bad ones "
        "(based on the top retrieval scores, before the LLM is called).",
        "",
        "| MIN_SIMILARITY | Answerable: right passage kept | Out-of-scope: blocked |",
        "|---|---|---|",
    ]
    for row in report["sweep"]:
        lines.append(
            f"| {row['threshold']:.2f} | {_pct(row['answerable_kept'], na)} | "
            f"{_pct(row['out_of_scope_blocked'], no)} |"
        )
    lines += [
        "",
        f"Top scores, answerable questions: {report['top_scores_answerable']}",
        "",
        f"Top scores, out-of-scope questions: {report['top_scores_out_of_scope']}",
        "",
        "## Failures",
        "",
    ]
    lines += [f"- {f}" for f in report["failures"]] or ["None in this run."]
    return "\n".join(lines) + "\n"


def main() -> int:
    # Use a separate index so the evaluation never touches your real documents.
    os.environ["DATA_DIR"] = "data/eval"

    from app.config import settings
    from app.services import vector_store
    from app.services.embeddings import EmbeddingError
    from app.services.ingestion import index_pdf
    from app.services.rag import RAGError, answer_question
    from scripts.make_sample_docs import generate

    if not settings.openai_api_key:
        print("OPENAI_API_KEY is missing. Add it to your .env file.")
        return 1

    questions = json.loads(QUESTIONS_PATH.read_text())
    pdfs = sorted(SAMPLE_DIR.glob("*.pdf")) or generate(SAMPLE_DIR)

    shutil.rmtree(settings.chroma_dir, ignore_errors=True)
    vector_store._collection.cache_clear()
    for pdf in pdfs:
        result = index_pdf(pdf.read_bytes(), pdf.name)
        print(f"Indexed {pdf.name}: {result.pages} pages, {result.chunks} chunks")

    answers, latencies = [], []
    try:
        for i, q in enumerate(questions, start=1):
            started = time.perf_counter()
            answers.append(answer_question(q["question"]))
            latencies.append(time.perf_counter() - started)
            print(f"[{i}/{len(questions)}] {q['id']} {'answered' if answers[-1].found else 'refused '} "
                  f"top={answers[-1].top_score:.2f}  {q['question']}")
    except (EmbeddingError, RAGError) as exc:
        print(f"Stopped: {exc}")
        return 1

    report = score(questions, answers, latencies)
    meta = {
        "date": date.today().isoformat(),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "top_k": settings.top_k,
        "min_similarity": settings.min_similarity,
    }
    markdown = render_markdown(report, meta)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(markdown)
    print("\n" + markdown)
    print(f"Written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
