"""Cloud embeddings, persistent vector cache, and exactly one chat request."""

import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlsplit, urlunsplit, quote

import numpy as np
import requests

from .common import fingerprint


def post_json(endpoint, key_env, auth_header, payload, timeout):
    key = os.environ.get(key_env)
    if not key:
        raise ValueError(f"Set {key_env} in .env or the environment")
    headers = {"Content-Type": "application/json",
               auth_header: f"Bearer {key}" if auth_header.lower() == "authorization" else key}
    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        # Provider exceptions can contain URLs or request details. Keep secrets out of logs.
        raise RuntimeError(f"Cloud request failed ({type(exc).__name__}); no automatic retry") from None
    if not response.ok:
        raise RuntimeError(f"Cloud request returned HTTP {response.status_code}; check deployment, permissions and quota")
    return response.json()


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a nonempty finite matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Embedding contains a zero vector")
    return values / norms


def embedding_spec(backend="azure", predictor=None):
    if backend == "mpnet":
        if predictor is None or not hasattr(predictor, "encoder"):
            raise ValueError("MPNet embeddings require the existing frozen MPNet predictor")
        return {"backend": backend, "encoder": predictor.metadata["encoder_weights_sha256"],
                "tokenizer": predictor.metadata.get("tokenizer_sha256"),
                "configuration": predictor.metadata.get("encoder_configuration_sha256"),
                "max_length": predictor.metadata["max_length"], "mode": "full"}
    if backend == "demo":
        return {"backend": "demo", "model": "lexical-hash-fixture-v1", "dimensions": 256}
    if backend == "openai":
        return {"backend": backend, "model": os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                "endpoint": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/embeddings",
                "key_env": "OPENAI_API_KEY", "auth_header": "Authorization"}
    if backend != "azure":
        raise ValueError("Unsupported embedding backend")
    deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    endpoint = os.environ.get("AZURE_OPENAI_EMBEDDING_ENDPOINT")
    if not endpoint:
        resource = os.environ.get("AZURE_OPENAI_ENDPOINT") or os.environ.get("AZURE_CHAT_ENDPOINT")
        if not resource:
            raise ValueError("Set AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_EMBEDDING_ENDPOINT")
        parsed = urlsplit(resource)
        if "/deployments/" in parsed.path:
            # Preserve the existing resource's API version for deployment-style URLs.
            path = re.sub(r"/deployments/[^/]+/.*$", "/deployments/" + quote(deployment, safe="") + "/embeddings", parsed.path)
            endpoint = urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))
        else:
            endpoint = urlunsplit((parsed.scheme, parsed.netloc, "/openai/v1/embeddings", "", ""))
    return {"backend": backend, "model": deployment, "endpoint": endpoint,
            "key_env": "AZURE_OPENAI_API_KEY" if os.environ.get("AZURE_OPENAI_API_KEY") else "AZURE_API_KEY",
            "auth_header": "api-key"}


class Embedder:
    def __init__(self, spec, cache, predictor=None, *, batch_size=16):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 128:
            raise ValueError("Embedding batch size must be an integer from 1 to 128")
        self.batch_size = batch_size
        self.spec, self.predictor = spec, predictor
        self.namespace = fingerprint(spec)
        cache = Path(cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, dimension INTEGER, value BLOB)")

    def close(self):
        self.db.close()

    def encode(self, texts, progress=None):
        if not texts:
            raise ValueError("Cannot embed an empty batch")
        start = time.perf_counter()
        keys = [fingerprint([self.namespace, text]) for text in texts]
        stored, missing = {}, {}
        for key, text in zip(keys, texts):
            if key in stored or key in missing:
                continue
            found = self.db.execute("SELECT dimension, value FROM vectors WHERE key=?", (key,)).fetchone()
            if found:
                vector = np.frombuffer(found[1], dtype=np.float32).copy()
                if len(vector) != found[0]:
                    raise ValueError("Invalid embedding cache entry")
                stored[key] = vector
            else:
                missing[key] = text
        tokens, requests_made = 0, 0
        items = list(missing.items())
        cloud = self.spec["backend"] in ("azure", "openai")
        if cloud and any(not text or len(text.encode("utf-8")) > 8191 for _, text in items):
            raise ValueError("Cloud embedding inputs must be nonempty and <=8191 UTF-8 bytes; no silent truncation")
        batches, batch, batch_bytes = [], [], 0
        for item in items:
            size = len(item[1].encode("utf-8"))
            # UTF-8 bytes upper-bound token count. Keep even larger batches
            # below 131,056 bytes, safely inside the 300,000-token API limit.
            if batch and (len(batch) == self.batch_size or (cloud and batch_bytes + size > 16 * 8191)):
                batches.append(batch)
                batch, batch_bytes = [], 0
            batch.append(item)
            batch_bytes += size
        if batch:
            batches.append(batch)
        for batch in batches:
            content = [text for _, text in batch]
            backend = self.spec["backend"]
            if backend == "mpnet":
                vectors, _ = self.predictor.encoder.encode(content, mode="full")
            elif backend == "demo":
                vectors = np.zeros((len(content), self.spec["dimensions"]), dtype=np.float32)
                for i, text in enumerate(content):
                    for word in re.findall(r"\w+", text.casefold()):
                        vectors[i, int(fingerprint(word)[:8], 16) % vectors.shape[1]] += 1
            else:
                response = post_json(self.spec["endpoint"], self.spec["key_env"], self.spec["auth_header"],
                                     {"model": self.spec["model"], "input": content, "encoding_format": "float"}, 120)
                data = sorted(response["data"], key=lambda item: item["index"])
                if [item["index"] for item in data] != list(range(len(content))):
                    raise ValueError("Embedding API returned missing or duplicate indices")
                vectors = [item["embedding"] for item in data]
                usage = response.get("usage", {})
                count = usage.get("total_tokens", usage.get("prompt_tokens"))
                tokens = None if tokens is None or count is None else tokens + int(count)
                requests_made += 1
            vectors = unit(vectors)
            if len(vectors) != len(batch):
                raise ValueError("Embedding count mismatch")
            for (key, _), vector in zip(batch, vectors):
                stored[key] = vector
                self.db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", (key, len(vector), vector.tobytes()))
            self.db.commit()
            if progress is not None:
                progress({"new_vectors": len(batch), "api_requests": int(cloud),
                          "api_tokens": count if cloud else None})
        return unit([stored[key] for key in keys]), {
            "backend": self.spec["backend"], "seconds": time.perf_counter() - start,
            "cache_hits": len(texts) - len(missing), "new_vectors": len(missing),
            "api_requests": requests_made, "api_tokens": tokens if self.spec["backend"] in ("azure", "openai") else None}


def usage_of(response):
    usage = response.get("usage") or {}
    result = {name: usage.get(name) for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    for key, value in result.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"Invalid API-reported {key}")
    if result["total_tokens"] is None and all(result[k] is not None for k in ("prompt_tokens", "completion_tokens")):
        result["total_tokens"] = result["prompt_tokens"] + result["completion_tokens"]
    result["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    result["cached_prompt_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    result["source"] = "api" if usage else "unavailable"
    return result


def answer_once(model, text, config):
    """One request, n=1, no tools, retries, hidden judges or second answering model."""
    body = dict(model["extra_body"])
    body.update(model=model["model"], messages=[{"role": "system", "content": config["system_prompt"]},
                                             {"role": "user", "content": text}], n=1,
                **{model["token_limit_field"]: config["max_output_tokens"]})
    start = time.perf_counter()
    response = post_json(model["endpoint"], model["api_key_env"], model["auth_header"], body, config["timeout"])
    seconds = time.perf_counter() - start
    choices = response.get("choices", [])
    if len(choices) != 1:
        raise RuntimeError("Expected exactly one answer choice")
    choice = choices[0]
    content = choice.get("message", {}).get("content")
    usage = usage_of(response)
    p, c = usage["prompt_tokens"], usage["completion_tokens"]
    rates = (model["input_usd_per_million"], model["output_usd_per_million"])
    # Existing zero rates mean unconfigured, not a claim that the cloud call is free.
    cost = (p*rates[0] + c*rates[1])/1e6 if p is not None and c is not None and all(r > 0 for r in rates) else None
    return {"status": "ok" if content and choice.get("finish_reason") == "stop" else "incomplete",
            "answer": content, "answer_seconds": seconds, "usage": usage,
            "finish_reason": choice.get("finish_reason"), "response_model": response.get("model"),
            "response_id": response.get("id"), "estimated_answer_cost_usd": cost,
            "cost_basis": "configured uncached token rates; excludes discounts" if cost is not None else "rates or usage unavailable"}
