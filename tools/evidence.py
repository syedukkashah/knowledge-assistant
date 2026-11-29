"""Small reproducibility manifest shared by capture commands."""
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from server.config import CONFIG


def manifest():
    packages = {}
    for package in ("mcp", "chromadb", "ollama", "sentence-transformers", "torch", "transformers", "jsonschema"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "unavailable"
    files = [*Path("src").rglob("*.py"), *Path("steps").glob("*.py"),
             *Path("tools").glob("*.py"), *Path("tests").rglob("*.py"),
             *Path("data/documents").glob("*.txt"), Path("uv.lock"), Path("pyproject.toml"),
             *Path("evaluation").glob("*.json"), Path("Dockerfile"), Path("docker-compose.yml"),
             Path("README.md")]
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "platform": platform.platform(), "packages": packages, "configuration": {k: str(v) for k,v in CONFIG.items()},
        "upstream_commit": "8d5093bef59ebc7049aef1338f01428a0ecd546e",
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}}
    if os.environ.get("HF_HOME"):
        reference = Path(os.environ["HF_HOME"]) / "hub" / "models--intfloat--multilingual-e5-small" / "refs" / "main"
        if reference.exists():
            payload["embedding_revision"] = reference.read_text().strip()
    try:
        payload["worktree_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        payload["worktree_head"] = "unavailable"
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    for endpoint in ("version", "tags", "ps"):
        try:
            with urllib.request.urlopen(host + "/api/" + endpoint, timeout=5) as response:
                payload["ollama_" + endpoint] = json.load(response)
        except Exception as exc:
            payload["ollama_" + endpoint] = {"error": str(exc)}
    try:
        request = urllib.request.Request(host + "/api/show", method="POST",
            data=json.dumps({"model": CONFIG["ollama_model"]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as response:
            details = json.load(response)
        payload["selected_model"] = {k: details.get(k) for k in ("details", "capabilities", "parameters")}
        payload["selected_model"]["template_sha256"] = hashlib.sha256(details.get("template", "").encode()).hexdigest()
    except Exception as exc:
        payload["selected_model"] = {"error": str(exc)}
    return payload


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def encode(value):
        # Chroma 1.5 exposes a live embedding-function object in collection
        # configuration; retain its real serializable model configuration.
        if hasattr(value, "get_config"):
            return {"name": value.name(), "configuration": value.get_config()}
        raise TypeError(f"Unsupported evidence type: {type(value).__name__}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=encode), encoding="utf-8")
