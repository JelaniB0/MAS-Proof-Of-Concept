"""Configuration, artifact identities and question handling. Never serialize secrets."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("weak", "intermediate", "strong")
DEFAULT_PREDICTOR = ROOT / "BAMAS/difficulty/runs/all_routerbench_v1/main/selected_model"
DEFAULT_PREPARED = ROOT / "BAMAS/difficulty/runs/all_routerbench_v1/prepared/main"
DEFAULT_OUTPUT = ROOT / "BAMAS/single_agent/outputs"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected an object")
                rows.append(row)
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_env(path):
    """Read conventional KEY=value lines without overriding the process environment."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
            raise ValueError("Invalid .env entry (expected KEY=value)")
        if value.startswith(('"', "'")):
            quote = value[0]
            end = value.find(quote, 1)
            if end < 0 or (value[end+1:].strip() and not value[end+1:].strip().startswith("#")):
                raise ValueError(f"Invalid quoted .env value for {key}")
            value = value[1:end]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        os.environ.setdefault(key, value)


def expand(value):
    if isinstance(value, str):
        def replace(match):
            name = match.group(1)
            if not os.environ.get(name):
                raise ValueError(f"Set {name} in .env or the environment")
            return os.environ[name]
        return re.sub(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}", replace, value)
    if isinstance(value, list):
        return [expand(item) for item in value]
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    return value


def normalize(text):
    # Reuse exactly the existing predictor's versioned task-text transformation.
    from BAMAS.difficulty.inputs import task_text
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Question must be nonempty text")
    result = task_text(text).strip()
    if not result:
        raise ValueError("Question is empty after task normalization")
    return result


def question_key(text):
    return fingerprint(re.sub(r"\s+", " ", unicodedata.normalize("NFKC", normalize(text)).casefold()).strip())


def text_of(row):
    for name in ("question", "prompt", "task_description"):
        if isinstance(row.get(name), str) and row[name].strip():
            return normalize(row[name])
    raise ValueError("Each task needs question, prompt or task_description")


def number(value, name, low=0, high=float("inf")):
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name}")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite in [{low}, {high}]")
    return value


def load_config(path):
    raw = read_json(path)
    # Existing cheap/medium/strong configs need no edits or credential copies.
    representatives = {group: raw.get(key) for group, key in zip(
        GROUPS, ("cheap_model", "medium_model", "strong_model"))}
    models = []
    for original in raw["models"]:
        group = original.get("pool") or next((g for g, mid in representatives.items() if mid == original["id"]), None)
        if group is None:
            continue
        if group not in GROUPS:
            raise ValueError(f"Unknown pool: {group}")
        if original.get("protocol", "chat") != "chat":
            raise ValueError("This runner supports chat-completions cloud configurations")
        allowed = ("id", "provider", "model", "endpoint", "api_key_env", "auth_header",
                   "token_limit_field", "extra_body", "input_usd_per_million", "output_usd_per_million")
        model = expand({k: original[k] for k in allowed if k in original})
        if any(k in original for k in ("api_key", "headers")):
            raise ValueError("Use api_key_env instead of inline credentials/headers")
        for key in ("id", "model", "endpoint", "api_key_env"):
            if not isinstance(model.get(key), str) or not model[key].strip():
                raise ValueError(f"Each model needs {key}")
        # Azure's portal commonly provides the OpenAI-compatible base URL.
        # Raw HTTP calls need the chat operation appended; full URLs pass through.
        endpoint = urlsplit(model["endpoint"])
        endpoint_path = endpoint.path.rstrip("/")
        if endpoint_path.endswith("/v1"):
            model["endpoint"] = urlunsplit((endpoint.scheme, endpoint.netloc,
                endpoint_path + "/chat/completions", endpoint.query, endpoint.fragment))
        model["pool"] = group
        model.setdefault("auth_header", "Authorization")
        model.setdefault("token_limit_field", "max_completion_tokens")
        if model["token_limit_field"] not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("Unsupported chat token limit field")
        extra = model.setdefault("extra_body", {})
        if set(extra) - {"reasoning_effort", "temperature", "top_p", "seed", "reasoning_format"}:
            raise ValueError("extra_body supports only sampling/reasoning settings; exactly one answer is required")
        for field in ("input_usd_per_million", "output_usd_per_million"):
            model[field] = number(model.get(field, 0), field)
        models.append(model)
    if {m["pool"] for m in models} != set(GROUPS) or len({m["id"] for m in models}) != len(models):
        raise ValueError("Configure all three nonempty pools and unique model IDs")
    limit = number(raw.get("max_output_tokens", 2048), "max_output_tokens", 1, 1000000)
    if int(limit) != limit:
        raise ValueError("max_output_tokens must be an integer")
    config = {"models": models, "max_output_tokens": int(limit),
              "timeout": number(raw.get("request_timeout_seconds", 120), "timeout", 1, 900),
              "system_prompt": raw.get("single_agent_system_prompt",
                  "Solve the user's task accurately. Give a concise explanation and clearly state the final answer.")}
    config["runtime_id"] = fingerprint(config)
    return config
