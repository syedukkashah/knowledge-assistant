"""Replay an actual saved capture for explanation; does not perform a live run."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--id")
parser.add_argument("--observations", action="store_true", help="Print complete observations instead of character counts")
args = parser.parse_args()
data = json.loads(Path(args.file).read_text(encoding="utf-8-sig"))
records = data.get("records", [data])
print("SAVED EVIDENCE REPLAY — no model or MCP call is being made")
for record in records:
    if args.id and record.get("id") != args.id:
        continue
    print(f"\n{record.get('id', '')} run={record['run_id']} model={record['configuration']['model']}")
    print(record["question"])
    for event in record["trace"]:
        iteration, kind = event["iteration"], event["event"]
        if kind == "decision":
            actions = event["message"].get("tool_calls", [])
            print(f"  {iteration}: model requested " + json.dumps(actions, ensure_ascii=False) if actions
                  else f"  {iteration}: model proposed a final response")
        elif kind == "observation":
            print(f"     MCP {event['name']} error={event['error']} ({len(event['text'])} characters)")
            if args.observations:
                print(event["text"])
        else:
            print(f"     {kind}: {event.get('reason', event.get('error', ''))}")
    print(f"{record['status']} / {record['stop_reason']} / {record['latency_seconds']} seconds")
    print(record["answer"])
