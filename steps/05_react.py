"""Run the explicit agent, or grounded one-shot comparison, over real MCP."""
import asyncio
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import ollama
from client.agent import Agent
from client.runtime import connect
from server.config import CONFIG


async def run(args):
    async with connect() as (session, tools):
        result = await Agent(session, ollama.AsyncClient(timeout=args.timeout), tools,
            model_name=CONFIG["ollama_model"], timeout=args.timeout, max_steps=args.max_steps).run(
                args.question, one_shot=args.one_shot,
                on_event=(lambda event: print(json.dumps(event, ensure_ascii=False), flush=True)) if args.stream else None)
    payload = asdict(result)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if result.status != "final":
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--one-shot", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output")
    parser.add_argument("--stream", action="store_true", help="Print observable decisions/results as they occur")
    asyncio.run(run(parser.parse_args()))
