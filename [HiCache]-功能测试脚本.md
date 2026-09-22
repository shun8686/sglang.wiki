```python
"""NPU HiCache L2/L3 coverage"""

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

class TestNPUHiCacheL2(CustomTestCase):
    """Exercise L3 load-back on NPU."""

    page_size = 128
    prompt_len = 3200
    max_total_tokens = 12800
    routed_dp_rank = 0
    
    base_url = URL_FOR_TEST

    @classmethod
    def _prompt(cls, seed: int) -> list[int]:
        rng = random.Random(seed)
        return [rng.randint(1, 30000) for _ in range(cls.prompt_len)]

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

    def test_npu_restores_from_l2(self):
        """ L2 eviction test """
        base_prompt = self._prompt(1)
        pressure_prompts = [self._prompt(seed) for seed in range(1002, 1005)]

        _flush_cache(self.base_url)
        first = self._generate_one(base_prompt, max_new_tokens=16)

        # Fill the 12800-token L1 cache and evict the oldest prefix (base_prompt) to the HiCache host tier.
        for prompt in pressure_prompts:
            self._generate_one(prompt, max_new_tokens=1)

        load_back = self._generate_one(
            base_prompt, max_new_tokens=16, return_logprob=True
        )
        meta_info = load_back["meta_info"]
        cached_details = meta_info.get("cached_tokens_details") or {}
        print(f"[1] load_back.cached_tokens_details={cached_details}\n")
        host_cached_tokens = int(cached_details.get("host", 0))
        self.assertGreater(
            host_cached_tokens,
            0,
            "Expected the original prefix to be restored from the HiCache host tier; "
            f"got cached_tokens={meta_info.get('cached_tokens')}, "
            f"cached_tokens_details={cached_details}",
        )

        self.assertEqual(
            load_back["text"],
            first["text"],
            "L2 restore changed deterministic generation output.",
        )

    def test_npu_restores_from_l3(self):
        """ L3 eviction test """
        _flush_cache(self.base_url)
        
        base_prompt = self._prompt(5)
        first = self._generate_one(base_prompt, max_new_tokens=16)
        first_meta = first["meta_info"]
        self.assertEqual(int(first_meta.get("cached_tokens", 0)), 0)

        # The first cache hit reaches write_through's hit-count
        # threshold and starts the asynchronous L1 -> L2 -> L3 copy.
        warm = self._generate_one(base_prompt, max_new_tokens=16)
        warm_details = warm["meta_info"].get("cached_tokens_details") or {}
        print(f"[L3-1] warm_meta.cached_tokens_details={warm_details}\n")
        self.assertGreater(
            int(warm_details.get("device", 0) or 0),
            0,
            f"Expected an L1 device hit; got meta_info={warm['meta_info']}",
        )
        self.assertEqual(
            int(warm_details.get("host", 0) or 0),
            0,
            f"Expected no L2 contribution: {warm_details}",
        )
        self.assertEqual(
            int(warm_details.get("storage", 0) or 0),
            0,
            f"Expected no L3 contribution: {warm_details}",
        )

        time.sleep(5)

        # Remove L1/L2 residency without clearing the file backend.
        _flush_cache(self.base_url)

        restored = self._generate_one(base_prompt, max_new_tokens=16)
        restored_meta = restored["meta_info"]
        details = restored_meta.get("cached_tokens_details") or {}

        print(f"[L3-2] restored_meta.cached_tokens_details={details}\n")
        self.assertGreater(
            int(details.get("storage", 0) or 0),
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
        print(f"[L3-3] restored_meta.cached_tokens_details={details}\n")
        self.assertGreater(
            int(details.get("device", 0) or 0),
            0,
            f"Expected an L1 device hit; got meta_info={restored_meta}",
        )


if __name__ == "__main__":
    unittest.main()
```