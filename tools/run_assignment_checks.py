"""Capture live one-shot/iterative evidence; failures remain visible and exit nonzero."""
import argparse
import asyncio
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import ollama
from client.agent import Agent
from client.runtime import connect
from server.config import CONFIG
from evidence import manifest, write_json


async def run(args):
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8-sig"))["cases"]
    if args.mode == "react":
        selected = [c for c in cases if c["id"] == "D1"] + [
            {"id": "D2", "question": "What time do you close on Sunday? Use one focused lookup and answer with a citation."},
            {"id": "D3", "question": "First list the available document filenames. Then use the returned filename for the food menu to fetch that full document and summarize its food options with citations."}]
    else:
        selected = [c for c in cases if c["id"].startswith("Q")]
    if args.ids:
        selected = [c for c in selected if c["id"] in args.ids.split(",")]
    metadata, records = manifest(), []
    metadata["question_file"] = {"path": args.questions,
        "sha256": hashlib.sha256(Path(args.questions).read_bytes()).hexdigest()}
    failed = False
    output = args.output or f"evidence/{'react_runs' if args.mode == 'react' else 'rag_answers'}.json"
    async with connect() as (session, tools):
        agent = Agent(session, ollama.AsyncClient(timeout=args.timeout), tools,
                      model_name=CONFIG["ollama_model"], timeout=args.timeout, max_steps=args.max_steps)
        for case in selected:
            event_path = Path(output).with_suffix(".events.jsonl")
            event_path.parent.mkdir(parents=True, exist_ok=True)
            def capture(event):
                with event_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"case": case["id"], **event}, ensure_ascii=False) + "\n")
            result = await agent.run(case["question"], one_shot=args.mode == "one-shot", on_event=capture)
            record = {"id": case["id"], "mode": args.mode, **asdict(result),
                      "assessment": {"status": "pending human review", "factual_correctness": None,
                                     "source_support": None, "omissions": None, "fabrication": None}}
            records.append(record)
            failed |= result.status != "final"
            write_json(output, {"manifest": metadata, "records": records})
            print(case["id"], result.status, result.stop_reason, result.iterations, flush=True)
            print(result.answer, flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["one-shot", "react"], default="react")
    parser.add_argument("--questions", default="evaluation/questions.json")
    parser.add_argument("--ids")
    parser.add_argument("--output")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-steps", type=int, default=8)
    asyncio.run(run(parser.parse_args()))
