"""Capture same-question/same-K retrieval. Expectations are not measured relevance."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from server.main import retrieve, get_collection
from evidence import manifest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="evaluation/questions.json")
    parser.add_argument("--output", default="evidence/retrieval_comparison.json")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8-sig"))["cases"][:5]
    records = []
    for mode, k in [("baseline", 5), ("baseline", args.k), ("chunked", args.k)]:
        for case in cases:
            start = perf_counter()
            hits = retrieve(case["question"], k, mode)
            sources = [h["metadata"]["source"] for h in hits]
            records.append({"id": case["id"], "question": case["question"], "mode": mode, "k": k,
                "hits": hits, "latency_seconds": perf_counter()-start,
                "context_characters": sum(len(h["text"]) for h in hits),
                "expected_sources": case["expected_sources"],
                "source_coverage_proxy": len(set(sources)&set(case["expected_sources"]))/len(case["expected_sources"]),
                "duplicate_source_hits": len(sources)-len(set(sources)),
                "assessment": {"status": "pending human review", "useful_hit_count": None,
                               "required_fact_coverage": None, "notes": "Source overlap alone does not establish factual coverage."}})
    semantic = cases[3]["question"]
    payload = {"manifest": manifest(), "collections": {m: get_collection(m).configuration for m in ("baseline", "chunked")},
        "method": "Same query, embedding and K=3 comparison; baseline K=5 separately retained. Human fact relevance required.",
        "records": records, "semantic_exact_phrase": {"question": semantic,
            "exact_phrase_matches": [p.name for p in Path("data/documents").glob("*.txt") if semantic.lower() in p.read_text(encoding="utf-8").lower()]}}
    write_json(args.output, payload)
    with open(Path(args.output).with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "mode", "k", "context_characters", "source_coverage_proxy", "duplicate_source_hits"])
        writer.writeheader()
        writer.writerows({key: record[key] for key in writer.fieldnames} for record in records)
    print(f"Captured {len(records)} actual retrieval runs in {args.output}; human relevance review remains.")


if __name__ == "__main__":
    main()
