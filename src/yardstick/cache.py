"""On-disk response cache.

The key is a SHA-256 over the provider's identity (provider plus endpoint), the model,
the system prompt, the user prompt, the parameters and the sample index. The sample index
is there on purpose: without it, every repeat of a case would replay the first response
and flake detection would report perfect consistency.

Entries are small JSON files written atomically (temp file + rename), so concurrent
runs sharing a cache directory never see half-written entries. An interrupted run loses
nothing that finished: re-running it replays the completed calls for free.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from yardstick.errors import CacheMissError
from yardstick.providers.base import Completion, Provider, Request

log = logging.getLogger(__name__)

CacheMode = Literal["use", "refresh", "off", "only"]
_KEY_VERSION = 1


class ResponseCache:
    """`use` reads and writes, `refresh` only writes, `only` replays and fails on a miss."""

    def __init__(self, root: Path, mode: CacheMode = "use") -> None:
        self.root = root
        self.mode = mode
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(identity: str, request: Request) -> str:
        material = {
            "v": _KEY_VERSION,
            "identity": identity,
            "model": request.model,
            "system": request.system,
            "prompt": request.prompt,
            "params": dict(request.params),
            "sample": request.sample,
        }
        blob = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        path = self._path(key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            return Completion(**entry["completion"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("ignoring unreadable cache entry %s: %s", path.name, exc)
            return None

    def put(self, key: str, completion: Completion, *, request: Request) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": request.model,
            "sample": request.sample,
            "completion": dataclasses.asdict(completion),
        }
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entry, f, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


async def cached_complete(
    provider: Provider, request: Request, cache: ResponseCache | None
) -> tuple[Completion, bool]:
    """Complete through the cache. Returns the completion and whether it was a cache hit."""
    if cache is None or cache.mode == "off" or not provider.cacheable:
        return await provider.complete(request), False

    key = cache.key(provider.cache_identity, request)
    if cache.mode in ("use", "only"):
        hit = cache.get(key)
        if hit is not None:
            cache.hits += 1
            return hit, True
        if cache.mode == "only":
            raise CacheMissError(
                f"no cached response for {request.model} (sample {request.sample}, "
                f"key {key[:12]}); run without --cache only to record it"
            )
    cache.misses += 1
    completion = await provider.complete(request)
    cache.put(key, completion, request=request)
    return completion, False
