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