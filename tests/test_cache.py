import asyncio
import json
from typing import Any

import pytest

from yardstick.cache import ResponseCache, cached_complete
from yardstick.errors import CacheMissError
from yardstick.providers.base import Completion, Request


class CountingProvider:
    name = "stub"
    cache_identity = "stub:local"
    cacheable = True

    def __init__(self):
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        return Completion(f"answer {self.calls}", 10, 3, 0.25, "end_turn", request.model)

    async def aclose(self):
        pass


REQ = Request(model="m", prompt="2+2?", system="terse", params={"max_tokens": 50, "effort": "low"})


async def test_miss_then_hit(tmp_path):
    cache = ResponseCache(tmp_path)
    provider = CountingProvider()
    first, hit1 = await cached_complete(provider, REQ, cache)
    second, hit2 = await cached_complete(provider, REQ, cache)
    assert (hit1, hit2) == (False, True)
    assert first == second
    assert provider.calls == 1
    assert (cache.hits, cache.misses) == (1, 1)


def test_key_ignores_param_order_but_not_values():
    key = ResponseCache.key
    a = Request(model="m", prompt="p", params={"max_tokens": 50, "effort": "low"})
    b = Request(model="m", prompt="p", params={"effort": "low", "max_tokens": 50})
    assert key("x", a) == key("x", b)
    assert key("x", a) != key("x", Request(model="m", prompt="p", params={"max_tokens": 51}))


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"prompt": "2+3?"},
        {"system": None},
        {"sample": 1},
    ],
)
def test_key_changes_with_every_input(change):
    fields: dict[str, Any] = {"model": "m", "prompt": "2+2?", "system": "terse", "sample": 0}
    base = Request(**fields)
    changed = Request(**{**fields, **change})
    assert ResponseCache.key("x", base) != ResponseCache.key("x", changed)
    assert ResponseCache.key("x", base) != ResponseCache.key("y", base)


async def test_repeats_are_cached_separately(tmp_path):
    cache = ResponseCache(tmp_path)
    provider = CountingProvider()
    outputs = [
        (await cached_complete(provider, Request(model="m", prompt="p", sample=i), cache))[0].text
        for i in range(3)
    ]
    assert outputs == ["answer 1", "answer 2", "answer 3"]


async def test_only_mode_replays_and_fails_on_miss(tmp_path):
    provider = CountingProvider()
    await cached_complete(provider, REQ, ResponseCache(tmp_path))
    replay = ResponseCache(tmp_path, mode="only")
    completion, hit = await cached_complete(provider, REQ, replay)
    assert hit
    assert completion.text == "answer 1"
    with pytest.raises(CacheMissError, match="sample 4"):
        await cached_complete(provider, Request(model="m", prompt="p", sample=4), replay)
    assert provider.calls == 1


async def test_refresh_mode_overwrites(tmp_path):
    provider = CountingProvider()
    await cached_complete(provider, REQ, ResponseCache(tmp_path))
    await cached_complete(provider, REQ, ResponseCache(tmp_path, mode="refresh"))
    completion, hit = await cached_complete(provider, REQ, ResponseCache(tmp_path))
    assert hit
    assert completion.text == "answer 2"


async def test_off_mode_and_uncacheable_providers_bypass_the_cache(tmp_path):
    provider = CountingProvider()
    await cached_complete(provider, REQ, ResponseCache(tmp_path, mode="off"))
    provider.cacheable = False
    await cached_complete(provider, REQ, ResponseCache(tmp_path))
    assert provider.calls == 2
    assert not any(tmp_path.rglob("*.json"))


async def test_corrupt_entry_is_a_miss_and_gets_rewritten(tmp_path):
    cache = ResponseCache(tmp_path)
    key = cache.key("stub:local", REQ)
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    completion, hit = await cached_complete(CountingProvider(), REQ, cache)
    assert not hit
    assert json.loads(path.read_text(encoding="utf-8"))["completion"]["text"] == completion.text


async def test_unicode_round_trips(tmp_path):
    class Arabic(CountingProvider):
        async def complete(self, request):
            return Completion("السلام عليكم ٢٠٢٤", 1, 1, 0.1)

    cache = ResponseCache(tmp_path)
    await cached_complete(Arabic(), REQ, cache)
    completion, hit = await cached_complete(Arabic(), REQ, cache)
    assert hit
    assert completion.text == "السلام عليكم ٢٠٢٤"


async def test_concurrent_writers_leave_only_complete_entries(tmp_path):
    cache = ResponseCache(tmp_path, mode="refresh")
    provider = CountingProvider()
    await asyncio.gather(*(cached_complete(provider, REQ, cache) for _ in range(50)))
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))["completion"]["input_tokens"] == 10
    assert not list(tmp_path.rglob(".tmp-*"))
