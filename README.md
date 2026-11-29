# Knowledge Assistant — The Wandering Kettle

A local question-answering assistant for seven fictional café documents. It uses
ChromaDB retrieval, multilingual E5 embeddings, an MCP server, and Ollama models.
The Python client supports grounded one-shot answers and an explicit iterative
ReAct loop with tool validation, visible observations, and bounded stopping.

## Assignment outputs

- [Report (PDF)](submission/report.pdf)
- [Report (editable DOCX)](submission/report.docx)
- [Terminal demonstration (MP4)](submission/knowledge-assistant-demo-3x.mp4)

The video is the current 3:02 cropped, captioned 3× review edit, with sped-up
source audio and no added narration. The user's final narration is pending.

| Part | Implementation and evidence |
| --- | --- |
| A — Retrieval | Whole-document baseline versus titled chunks; five questions at the same K=3. [Exact results and judgments](evidence/retrieval_comparison.json), [CSV](evidence/retrieval_comparison.csv). |
| B — MCP | Raw JSON-RPC and SDK clients discover and call `search`, `list_documents`, and `get_document`. [Wire capture](evidence/mcp_wire.jsonl), [request/response pair](evidence/mcp_round_trip.json). |
| C — LLM and RAG | One tool-selection round, at most one tool execution, then a separate answer round. [Selected examples](evidence/part_c_demonstrations.json) retain exact prompts, source captures, and reviews. |
| D — ReAct | Repeated model decisions, validated MCP actions, observations, and final answer or incomplete stop. [Canonical captured runs](evidence/react_runs.json) include single-tool and filename-dependent examples; the [current manual challenge](evidence/manual-20261129-213018/challenge.json) is a separate run. |

## Repository layout

```text
src/server/       MCP tools, embeddings, chunking, and indexer
src/client/       Ollama adapter, MCP connection, and explicit agent loop
steps/           Progressive examples 01–05: vector, raw MCP, SDK, RAG, ReAct
data/documents/   Seven unchanged fictional source texts
evaluation/       Question fixtures and expected facts, not measured results
tests/            Unit simulations and real MCP/retrieval integration tests
tools/            Retrieval evaluation, live captures, queries, and saved-run display
evidence/         Selected execution outputs supporting the report
submission/       Report PDF/DOCX and terminal MP4
```

## Dependencies and native setup

The verified native environment used Python 3.12.6 and the locked dependency
stack: MCP 2.0.0, ChromaDB 1.5.9, Ollama Python client 0.6.2,
sentence-transformers 5.7.0, PyTorch 2.13.0+cpu, transformers 5.15.0, and
jsonschema 4.26.0. `uv.lock` also pins the development/test dependencies.
Install Python 3.12, uv, and Ollama, then run these PowerShell commands from
the repository root. Package, embedding, and model downloads require network
access and several GB of storage; no paid API or API key is required.

```powershell
uv sync --locked --python 3.12
$env:PYTHONUTF8 = '1'
$env:HF_HOME = "$PWD/.cache/huggingface"
```

Start Ollama in a separate terminal if its service is not already running:

```powershell
ollama serve
```

In the client terminal, pull and select the model used for the recorded 4B
iterative examples, then build both retrieval collections:

```powershell
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
ollama pull qwen3:4b-instruct-2507-q4_K_M
$env:OLLAMA_MODEL = 'qwen3:4b-instruct-2507-q4_K_M'
& .venv/Scripts/python.exe -m server.indexer
& .venv/Scripts/python.exe -m client.main
```

The interactive client accepts questions until `quit`. The source default is
`qwen3:1.7b`; set `OLLAMA_MODEL` explicitly before starting a client. To use the
model in the selected Part C captures:

```powershell
ollama pull qwen3:8b-q4_K_M
$env:OLLAMA_MODEL = 'qwen3:8b-q4_K_M'
```

To run the original 1.7B teaching example, pull `qwen3:1.7b` and set
`OLLAMA_MODEL` to that tag first. Model size affects memory use and latency;
the 1.7B trials did not reliably satisfy the assignment's answer requirements.

## Run Parts A–D

Run the progressive examples after indexing. Step 04 retains the original
two-call teaching flow; `client.main` and Step 05's `--one-shot` mode use the
strengthened grounded one-shot flow.

```powershell
& .venv/Scripts/python.exe steps/01_chromadb.py
$env:RAG_WIRE_CAPTURE = 'evidence/new_mcp_wire.jsonl'
& .venv/Scripts/python.exe steps/02_mcp_raw.py
Remove-Item Env:RAG_WIRE_CAPTURE
& .venv/Scripts/python.exe steps/03_mcp_sdk.py
& .venv/Scripts/python.exe steps/04_rag.py
& .venv/Scripts/python.exe steps/05_react.py "What time does the cafe close on Sunday?" --one-shot --output evidence/new_one_shot_example.json
& .venv/Scripts/python.exe steps/05_react.py "I'm planning to visit the cafe with my cat. Can I sit outside, what food options are available, and are there any allergy considerations I should know about?" --max-steps 10 --timeout 300 --stream --output evidence/new_challenge.json
```

Capture fresh retrieval and assignment runs without replacing the saved outputs:

```powershell
& .venv/Scripts/python.exe tools/evaluate_retrieval.py --output evidence/new_retrieval.json
& .venv/Scripts/python.exe tools/run_assignment_checks.py --mode one-shot --output evidence/new_one_shot.json
$env:OLLAMA_MODEL = 'qwen3:4b-instruct-2507-q4_K_M'
& .venv/Scripts/python.exe tools/run_assignment_checks.py --mode react --max-steps 10 --timeout 300 --output evidence/new_react.json
& .venv/Scripts/python.exe tools/query_chromadb.py
& .venv/Scripts/python.exe tools/show_run.py evidence/react_runs.json --id D1 --observations
```

`show_run.py` displays saved evidence and makes no model or MCP calls.
`run_assignment_checks.py` exits nonzero when any selected run is incomplete;
its `final` status does not grade factual correctness. New runs require source
review. Evaluation fixtures hold expectations, and saved assessments apply only
to their exact captured runs.

```powershell
& .venv/Scripts/python.exe -m pytest tests/unit -q
& .venv/Scripts/python.exe -m pytest -q
```

The recorded native suite passed 56 tests. Integration tests use a real MCP
child process and embeddings with isolated test databases; unit simulations
exercise validation, errors, history, multiple calls, and stopping.

## Retrieval and answer limitations

E5 uses 384-dimensional vectors with `passage: ` for indexed text and `query: `
for searches. Full files remain in `documents`; titled, token-bounded passages
are stored in `document_chunks`. Set `RAG_RETRIEVAL_MODE=baseline` or `chunked`
(default) before starting the MCP server. `search` accepts K=1–10; K is a result
count and distance is not confidence. Whole-file baseline embeddings can
truncate long files, while exact filename retrieval returns the full text.

The five-case K=3 comparison reduced context from 21,031 to 5,373 characters;
saved source judgments report 86.67%→100% required-fact coverage and
40%→53.33% useful-hit precision. This is a small corpus comparison, not a general
accuracy benchmark. Chunks can lose neighboring conditions and duplicate sources.

Dogs are documented on the terrace; ordinary pet cats are unspecified. Allergy
answers must preserve staff notification, shared preparation and possible traces,
toast's butter omission, pastry nut risk, and variable soup ingredients. Neither
retrieval nor source citations prove an answer follows the evidence. Narrow
validation checks catch some omissions and contradictions, but factual review
remains necessary: the current manual challenge completes its tool loop while
misattaching a soup qualification, and saved one-shot trials retain arithmetic,
idiom, and attribution errors. Historical Part C selections are separate captures,
not a consecutive success rate. The report records these limitations.

## Optional Docker setup — unverified

The Docker files are supplied, but the assignment was verified natively;
Docker execution remains unverified. Docker uses the checked-in Python 3.14
pin, while native setup explicitly selects Python 3.12.

```powershell
$env:OLLAMA_MODEL = 'qwen3:4b-instruct-2507-q4_K_M'
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
docker compose exec app uv run --locked python -m server.indexer
docker compose exec app uv run --locked python -m client.main
docker compose exec app uv run --locked pytest -q
docker compose down
```

The optional `docker-compose.native.yml` override publishes Ollama on loopback
for native clients. Generated vector stores, environments, caches, and fresh
capture outputs remain local.

## Credits and distribution

Based on [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch/tree/8d5093bef59ebc7049aef1338f01428a0ecd546e)
at commit `8d5093bef59ebc7049aef1338f01428a0ecd546e`. The upstream snapshot has
no license file; this repository is intended for the user's private assignment
distribution and does not add an open-source license. The report's `UPSTREAM.md`
credit refers to this same upstream source; attribution is provided here.
