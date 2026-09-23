```shell
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY

MODEL_PATH="${MODEL_PATH:-/home/weights/DeepSeek-V4-Flash-0731-w8a8}"
python3 -m sglang.benchmark.serving \
  --host 127.0.0.1 \
  --port 30122 \
  --backend sglang \
  --dataset-name generated-shared-prefix \
  --backend sglang \
  --gsp-num-groups 3 \
  --gsp-prompts-per-group 32 \
  --gsp-system-prompt-len 57344 \
  --gsp-question-len 6144 \
  --gsp-output-len 1024 \
  --max-concurrency 32 \
  --random-range-ratio 1 \
  --seed 100 \
  --model $MODEL_PATH \
  --tokenizer $MODEL_PATH \
  --warmup-requests 16 \
  --cache-report 
```


```python
"""
NPU HiCache L2/L3 coverage

Set max_total_tokens to 12800.
Set chunked_prefill_size to 1024.

"""

import random
import os
import shutil
import time
import unittest

import requests
from sglang.test.kl_test_utils import (
    _extract_output_logprobs,
    _flush_cache,
    _generate,
    _get_input_logprobs,
    compare_kl_divergence,
)
from sglang.test.test_utils import (
    CustomTestCase,
)

URL_FOR_TEST = "http://127.0.0.1:8869"

class TestNPUHiCache(CustomTestCase):
    """Exercise load-back on NPU."""

    page_size = 128
    prompt_len = 3200
    max_total_tokens = 12800
    routed_dp_rank = 0

    @classmethod
    def _clear_storage_backend ( cls ):
        requests.post( f" {cls.base_url}/hicache/storage-backend/clear" , timeout= 60 ).raise_for_status()
    
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.base_url = URL_FOR_TEST
        _flush_cache(cls.base_url)
        cls._clear_storage_backend()

    @classmethod
    def _prompt(cls, seed: int) -> list[int]:
        nonce = int (time.time()) & 0xFFFF
        rng = random.Random((seed * 1_000_003 ) ^ nonce)
        return [rng.randint( 1 , 30000 ) for _ in range (cls.prompt_len)]

    def _generate_one(self, input_ids, max_new_tokens, return_logprob=False):
        results = _generate(
            self.base_url,
            [input_ids],
            max_new_tokens=max_new_tokens,
            return_logprob=return_logprob,
            temperature=0,
            routed_dp_rank=self.routed_dp_rank,
        )
        self.assertEqual(len(results), 1)
        return results[0]

    def test_npu_restores_from_l2(self, pressure_prompts_num: int = 3, expect_evict: bool = True):
        """ L2 evict and restore test """
        base_prompt = self._prompt(1)
        seed = 1000
        pressure_prompts = [self._prompt(seed) for seed in range(seed, seed + pressure_prompts_num)]

        _flush_cache(self.base_url)
        first = self._generate_one(base_prompt, max_new_tokens=16)
        first_meta = first["meta_info"]
        cached_details = first_meta.get("cached_tokens_details") or {}
        print(f"[L2][1] first_meta.cached_tokens_details={cached_details}")

        # Fill the 12800-token L1 cache and evict the oldest prefix (base_prompt) to the HiCache host tier.
        for prompt in pressure_prompts:
            self._generate_one(prompt, max_new_tokens=1)

        after_pressure = self._generate_one(
            base_prompt, max_new_tokens=16, return_logprob=True
        )
        meta_info = after_pressure["meta_info"]
        cached_tokens = meta_info.get("cached_tokens", 0)
        self.assertGreater(cached_tokens, 0, f"Expected cached_tokens to be greater than 0, got {cached_tokens}")
        cached_details = meta_info.get("cached_tokens_details") or {}
        print(f"[L2][2] after_pressure.cached_tokens_details={cached_details}")

        host_cached_tokens = int(cached_details.get("host", 0))
        storage_cached_tokens = int(cached_details.get("storage", 0))
        if (expect_evict):
            self.assertGreater(
                host_cached_tokens,
                0,
                "Expected the original prefix to be restored from the HiCache host tier; "
                f"got cached_tokens={meta_info.get('cached_tokens')}, "
                f"cached_tokens_details={cached_details}",
            )
            self.assertEqual(storage_cached_tokens, 0, f"Expected no L3 contribution: {cached_details}")
        else:
            self.assertEqual(
                host_cached_tokens,
                0,
                "Expected the original prefix not to be restored from the HiCache host tier; "
                f"got cached_tokens={meta_info.get('cached_tokens')}, "
                f"cached_tokens_details={cached_details}",
            )
            self.assertEqual(storage_cached_tokens, 0, f"Expected no L3 contribution: {cached_details}")
        self.assertEqual(
            after_pressure["text"],
            first["text"],
            "L2 restore changed deterministic generation output.",
        )

    def test_npu_only_l1(self):
        self.test_npu_restores_from_l2(pressure_prompts_num=2, expect_evict=False)

    def test_npu_restores_from_l3(self):
        """ L3 restore test """
        _flush_cache(self.base_url)
        
        base_prompt = self._prompt(5)
        first = self._generate_one(base_prompt, max_new_tokens=16)
        first_meta = first["meta_info"]
        first_details = first_meta.get("cached_tokens_details") or {}
        print(f"[L3][1] first_meta.cached_tokens_details={first_details}")
        self.assertEqual(int(first_meta.get("cached_tokens", 0)), 0)

        # The first cache hit reaches write_through's hit-count
        # threshold and starts the asynchronous L1 -> L2 -> L3 copy.
        warm = self._generate_one(base_prompt, max_new_tokens=16)
        warm_details = warm["meta_info"].get("cached_tokens_details") or {}
        print(f"[L3][2] warm_meta.cached_tokens_details={warm_details}")

        device_cached_tokens = int(warm_details.get("device", 0))
        host_cached_tokens = int(warm_details.get("host", 0))
        storage_cached_tokens = int(warm_details.get("storage", 0))
        self.assertGreater(
            device_cached_tokens,
            0,
            f"Expected an L1 device hit: {warm_details}",
        )
        self.assertEqual(
            host_cached_tokens,
            0,
            f"Expected no L2 contribution: {warm_details}",
        )
        self.assertEqual(
            storage_cached_tokens,
            0,
            f"Expected no L3 contribution: {warm_details}",
        )

        time.sleep(5)

        # Remove L1/L2 residency without clearing the file backend.
        _flush_cache(self.base_url)

        restored = self._generate_one(base_prompt, max_new_tokens=16)
        restored_meta = restored["meta_info"]
        restored_details = restored_meta.get("cached_tokens_details") or {}
        print(f"[L3][3] restored_meta.cached_tokens_details={restored_details}")

        device_cached_tokens = int(restored_details.get("device", 0))
        host_cached_tokens = int(restored_details.get("host", 0))
        storage_cached_tokens = int(restored_details.get("storage", 0))
        self.assertEqual(
            device_cached_tokens,
            0,
            f"Expected no L1 device contribution: {restored_details}",
        )
        self.assertEqual(
            host_cached_tokens,
            0,
            f"Expected no L2 contribution: {restored_details}",
        )
        self.assertGreater(
            storage_cached_tokens,
            0,
            f"Expected an L3 storage hit; got meta_info={restored_meta}",
        )
        self.assertEqual(
            restored["text"],
            first["text"],
            "L3 restore changed deterministic generation output.",
        )

        # Hit restored device again.
        restored = self._generate_one(base_prompt, max_new_tokens=16)
        restored_meta = restored["meta_info"]
        details = restored_meta.get("cached_tokens_details") or {}
        print(f"[L3][4] restored_meta.cached_tokens_details={details}")
        self.assertGreater(
            int(details.get("device", 0) or 0),
            0,
            f"Expected an L1 device hit; got meta_info={restored_meta}",
        )


if __name__ == "__main__":
    unittest.main()

```
# new
```python
"""
NPU HiCache L2/L3 coverage

Server requirements (see launch script):
  --max-total-tokens 65536          (L1 device KV pool: 65536 / 128 = 512 pages)
  --chunked-prefill-size 65536
  --hicache-ratio 2                 (L2 host pool: 131200 tokens)
  --enable-hierarchical-cache
  --hicache-storage-backend npu_memcache
  --hicache-write-policy write_through
  SGLANG_NPU_HICACHE_MAMBA_IO=async

The model under test is a FULL + MAMBA hybrid whose radix cache is a
UnifiedRadixCache. Two model-specific behaviours shape this test:

1. One-round commit lag. A node only matches when its FULL pages AND its
   Mamba checkpoint state are resident. The checkpoint of a finished request
   is committed to the radix node only in that request's closing event round,
   which the NEXT request's prefix match has already passed, so a fresh
   prefix needs TWO priming requests and reports its first device hit only
   on the THIRD request:
     #1 cold      -> cached_tokens = 0
     #2 warm      -> cached_tokens = 0  (commit becomes visible after this round)
     #3 resident  -> cached_tokens = 3072, all served from device
   Verified identical under SGLANG_NPU_HICACHE_MAMBA_IO=sync and =async:
   that env var only selects the device<->host state-copy operator, not the
   commit/match ordering.
   The cached prefix of a 3200-token prompt is 3072 tokens (24 device pages):
   the Mamba checkpoint grid floors it.

2. Prompt distribution matters for the equality checks. Full prefill and
   checkpoint replay are not bit-identical in bf16 on the Ascend kernels, so
   greedy decoding of out-of-distribution random token ids (where every token
   is a near-tie) frequently flips after a load-back. The prompts here are
   therefore 3200-token windows of real natural language tokenized through the
   server, on which greedy decoding is stable and every load-back reproduces
   the resident output exactly.

Capacity: the 512-page device pool holds the base prefix plus 19 unique
3200-token peers empirically; 20 peers evict it to the host tier. The eviction
case uses 22 peers and the L1-only case 17 peers to keep a safety margin.

"""

import time
import unittest

import requests
from sglang.test.kl_test_utils import (
    _flush_cache,
    _generate,
)
from sglang.test.test_utils import (
    CustomTestCase,
)

URL_FOR_TEST = "http://127.0.0.1:8869"

# Natural-language corpus; tokenized once and sliced into disjoint
# prompt_len-token windows. Must be long enough for base + 22 pressure peers.
_CORPUS_PARAGRAPH = (
    "The history of artificial intelligence began in antiquity, with myths "
    "and stories of artificial beings endowed with intelligence by master "
    "craftsmen. Modern artificial intelligence research began in the middle "
    "of the twentieth century and has since transformed industry, science, "
    "medicine, transportation, education, finance, agriculture, energy, "
    "manufacturing, entertainment, communication, security, logistics, law, "
    "public administration, scientific discovery, creative work, software "
    "engineering, weather forecasting, space exploration, and everyday life. "
)
_CORPUS_REPEAT = 950
_PRESSURE_PEERS_EVICT = 22
_PRESSURE_PEERS_L1_ONLY = 17


class TestNPUHiCache(CustomTestCase):
    """Exercise load-back on NPU."""

    page_size = 128
    prompt_len = 3200
    # L1 device KV pool size, must match the server's --max-total-tokens.
    # 65536 tokens / 128 tokens per page = 512 device pages.
    max_total_tokens = 65536
    routed_dp_rank = 0

    @classmethod
    def _clear_storage_backend(cls):
        requests.post(
            f"{cls.base_url}/hicache/storage-backend/clear", timeout=60
        ).raise_for_status()

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.base_url = URL_FOR_TEST
        _flush_cache(cls.base_url)
        cls._clear_storage_backend()
        cls.prompts = cls._build_prompts()

    @classmethod
    def _build_prompts(cls):
        """Tokenize one natural-language corpus and slice it into disjoint
        prompt_len-token windows: prompts[0] is the base prefix, the rest are
        unique pressure prompts."""
        text = _CORPUS_PARAGRAPH * _CORPUS_REPEAT
        resp = requests.post(
            f"{cls.base_url}/tokenize", json={"prompt": text}, timeout=120
        )
        resp.raise_for_status()
        token_ids = resp.json()["tokens"]
        need = 1 + _PRESSURE_PEERS_EVICT
        prompts = [
            token_ids[i * cls.prompt_len : (i + 1) * cls.prompt_len]
            for i in range(need)
        ]
        assert all(len(p) == cls.prompt_len for p in prompts), (
            f"Corpus too short: only {len(token_ids)} tokens tokenized, "
            f"need {need * cls.prompt_len}"
        )
        return prompts

    def _generate_one(self, input_ids, max_new_tokens, return_logprob=False):
        results = _generate(
            self.base_url,
            [input_ids],
            max_new_tokens=max_new_tokens,
            return_logprob=return_logprob,
            temperature=0,
            routed_dp_rank=self.routed_dp_rank,
        )
        self.assertEqual(len(results), 1)
        return results[0]

    @staticmethod
    def _tier_details(meta_info):
        details = meta_info.get("cached_tokens_details") or {}
        return (
            int(meta_info.get("cached_tokens", 0) or 0),
            int(details.get("device", 0) or 0),
            int(details.get("host", 0) or 0),
            int(details.get("storage", 0) or 0),
        )

    def _prime_on_device(self, base_prompt):
        """Make base_prompt device-resident and return the first device-hit
        response (the deterministic-output reference).

        The mamba checkpoint commit of a finished request lands one event
        round after the next request's prefix match, so two priming requests
        are required before the third one is served from L1. Verified to
        hold under both SGLANG_NPU_HICACHE_MAMBA_IO=sync and =async.
        """
        self._generate_one(base_prompt, max_new_tokens=16)
        self._generate_one(base_prompt, max_new_tokens=16)
        resident = self._generate_one(base_prompt, max_new_tokens=16)
        cached, device, host, storage = self._tier_details(resident["meta_info"])
        print(f"[prime] cached={cached} device={device} host={host} storage={storage}")
        self.assertGreater(
            device,
            0,
            "Base prefix did not become device-resident after two priming "
            f"requests: {resident['meta_info']}",
        )
        self.assertEqual(host, 0, f"Unexpected L2 contribution while priming: {resident['meta_info']}")
        self.assertEqual(storage, 0, f"Unexpected L3 contribution while priming: {resident['meta_info']}")
        return resident

    def test_npu_restores_from_l2(
        self,
        pressure_prompts_num: int = _PRESSURE_PEERS_EVICT,
        expect_evict: bool = True,
    ):
        """L2 evict and restore test"""
        base_prompt = self.prompts[0]
        pressure_prompts = self.prompts[1 : 1 + pressure_prompts_num]

        _flush_cache(self.base_url)

        # Two priming rounds underwrite the async Mamba checkpoint; the third
        # request is the reference served entirely from L1 device.
        first = self._prime_on_device(base_prompt)

        # Fill the 65536-token (512-page) L1 cache with unique 3200-token
        # prompts and evict the oldest prefix (base_prompt) to the HiCache
        # host tier. Each peer permanently occupies ~24 cached device pages
        # (the 3200-token prompt floored to the 3072-token Mamba checkpoint
        # grid) plus a tail page; 22 peers push the base prefix out, 17 do not.
        for prompt in pressure_prompts:
            self._generate_one(prompt, max_new_tokens=1)

        after_pressure = self._generate_one(
            base_prompt, max_new_tokens=16, return_logprob=True
        )
        meta_info = after_pressure["meta_info"]
        cached_tokens, device, host, storage = self._tier_details(meta_info)
        print(
            f"[L2] n={pressure_prompts_num} expect_evict={expect_evict} "
            f"cached={cached_tokens} device={device} host={host} storage={storage}"
        )
        self.assertGreater(
            cached_tokens,
            0,
            f"Expected cached_tokens to be greater than 0, got {cached_tokens}",
        )
        self.assertEqual(
            storage,
            0,
            f"Expected no L3 contribution: {meta_info.get('cached_tokens_details')}",
        )
        if expect_evict:
            self.assertEqual(
                device,
                0,
                "Expected the base prefix gone from L1 after pressure; "
                f"got cached_tokens_details={meta_info.get('cached_tokens_details')}",
            )
            self.assertGreater(
                host,
                0,
                "Expected the original prefix to be restored from the HiCache host tier; "
                f"got cached_tokens={cached_tokens}, "
                f"cached_tokens_details={meta_info.get('cached_tokens_details')}",
            )
        else:
            self.assertGreater(
                device,
                0,
                "Expected the base prefix to stay on L1 under the pressure; "
                f"got cached_tokens_details={meta_info.get('cached_tokens_details')}",
            )
            self.assertEqual(
                host,
                0,
                "Expected the original prefix not to be restored from the HiCache host tier; "
                f"got cached_tokens={cached_tokens}, "
                f"cached_tokens_details={meta_info.get('cached_tokens_details')}",
            )
        self.assertEqual(
            after_pressure["text"],
            first["text"],
            "L2 restore changed deterministic generation output.",
        )

    def test_npu_only_l1(self):
        # 17 pressure prompts leave the base prefix comfortably inside the
        # 512-page L1 pool (eviction starts past 19 peers empirically), so it
        # is never demoted to the host tier.
        self.test_npu_restores_from_l2(
            pressure_prompts_num=_PRESSURE_PEERS_L1_ONLY, expect_evict=False
        )

    def test_npu_restores_from_l3(self):
        """L3 restore test"""
        _flush_cache(self.base_url)

        base_prompt = self.prompts[0]

        # First request is a cold miss.
        cold = self._generate_one(base_prompt, max_new_tokens=16)
        cold_meta = cold["meta_info"]
        print(f"[L3][1] cold_meta.cached_tokens_details={cold_meta.get('cached_tokens_details')}")
        self.assertEqual(int(cold_meta.get("cached_tokens", 0)), 0)

        # The second request is the "warm" hit that starts the L1 -> L2 -> L3
        # write-through. Its checkpoint is not matchable yet (the commit lands
        # one event round later), so it still reports zero cached tokens; the
        # prefix becomes device-resident only on the third request.
        warm = self._generate_one(base_prompt, max_new_tokens=16)
        print(f"[L3][2] warm_meta.cached_tokens_details={warm['meta_info'].get('cached_tokens_details')}")

        # The third request is the first real device hit and is used as the
        # deterministic-output reference below (full-prefill and
        # checkpoint-replay paths differ slightly in bf16, so the cold output
        # is not a valid reference).
        first = self._generate_one(base_prompt, max_new_tokens=16)
        first_meta = first["meta_info"]
        _, device, host, storage = self._tier_details(first_meta)
        print(f"[L3][3] resident cached_tokens_details={first_meta.get('cached_tokens_details')}")
        self.assertGreater(device, 0, f"Expected an L1 device hit: {first_meta}")
        self.assertEqual(host, 0, f"Expected no L2 contribution: {first_meta}")
        self.assertEqual(storage, 0, f"Expected no L3 contribution: {first_meta}")

        time.sleep(5)

        # Remove L1/L2 residency without clearing the storage (L3) backend.
        _flush_cache(self.base_url)

        restored = self._generate_one(base_prompt, max_new_tokens=16)
        restored_meta = restored["meta_info"]
        restored_details = restored_meta.get("cached_tokens_details") or {}
        print(f"[L3][4] restored_meta.cached_tokens_details={restored_details}")

        device = int(restored_details.get("device", 0))
        host = int(restored_details.get("host", 0))
        storage = int(restored_details.get("storage", 0))
        self.assertEqual(
            device,
            0,
            f"Expected no L1 device contribution: {restored_details}",
        )
        self.assertEqual(
            host,
            0,
            f"Expected no L2 contribution: {restored_details}",
        )
        self.assertGreater(
            storage,
            0,
            f"Expected an L3 storage hit; got meta_info={restored_meta}",
        )
        self.assertEqual(
            restored["text"],
            first["text"],
            "L3 restore changed deterministic generation output.",
        )

        # The load-back repopulates L1, so the next repeat is a device hit.
        restored = self._generate_one(base_prompt, max_new_tokens=16)
        restored_meta = restored["meta_info"]
        details = restored_meta.get("cached_tokens_details") or {}
        print(f"[L3][5] restored_meta.cached_tokens_details={details}")
        self.assertGreater(
            int(details.get("device", 0) or 0),
            0,
            f"Expected an L1 device hit; got meta_info={restored_meta}",
        )


if __name__ == "__main__":
    unittest.main()

```

```shell
curl --location 'http://127.0.0.1:8869/v1/chat/completions' \
--header 'Content-Type:application/json' \
--data '{
    "messages": [
        {"role": "user", "content": "The capital of France is"}
    ],
    "temperature": 0,
    "max_tokens": 100
}'
```