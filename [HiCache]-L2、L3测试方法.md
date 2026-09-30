# L2
## 启动sglang服务
脚本删掉--disable-radix-cache，并增加：
```shell
  --enable-hierarchical-cache \
  --hicache-io-backend kernel_ascend \
  --enable-cache-report \
  --hicache-ratio 2 \
  --hicache-write-policy write_through \
```
## 测试
### 精度测试
使用evalscope或aisbench测试即可，要求精度相比不开启hicache不恶化
### 使用benchserving压测，触发L1 cache驱逐到L2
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
  --gsp-system-prompt-len 28800 \
  --gsp-question-len 3200 \
  --gsp-output-len 1024 \
  --max-concurrency 32 \
  --random-range-ratio 1 \
  --seed 100 \
  --model $MODEL_PATH \
  --tokenizer $MODEL_PATH \
  --warmup-requests 16 \
  --cache-report 
```
结果能看到DEVICE（L1）和HOST(L2)的命中率

# L3
## 启动memcache服务
```启动命令
python -m sglang.srt.mem_cache.storage.npu_memcache.start_meta_service --config_path "metaservice_config.json"
```
metaservice_config.json的内容：
```json
{
    "meta_service_url": "tcp://141.61.94.103:5007",
    "config_store_url": "tcp://141.61.94.103:6007",
    "metrics_url": "http://141.61.94.103:8007"
}
```
其中，ip修改为运行改memcache服务的服务器的IP，可以选sglang服务器中的一台，端口可自定义

## 启动sglang服务
脚本删掉--disable-radix-cache，并增加：
```shell
  --enable-hierarchical-cache \
  --hicache-io-backend kernel_ascend \
  --enable-cache-report \
  --hicache-ratio 2 \
  --hicache-write-policy write_through \
  --hicache-storage-backend npu_memcache \
  --hicache-storage-backend-extra-config '{"meta_service_url":"tcp://141.61.94.103:5007", "config_store_url":"tcp://141.61.94.103:6007", "log_level":"info", "world_size":256, "protocol": "device_sdma", "dram_size": "30GB"}'
```
注意：  
1、IP和端口和上面memcache服务配置的IP和端口保持一致；  
2、"protocol"的值： A3是device_sdma，A5是device_urma；  
3、world_size设成：集群加起来所有的rank数（tp-size * pp-size）,包括P和D一起；  
4、dram_size设成：这是每个rank贡献出来多少，一般设30GB, rank多的话设置小一点，rank加起来128，dram_size可以设置为10G-20G  
   更准确点计算，在主机上执行free -g 看当前单节点可用内存，单节点可用内存除以单节点rank数，就得到最大dram_size，实际小一点  
<img width="1231" height="96" alt="image" src="https://github.com/user-attachments/assets/1a514a62-dd15-4473-9cd6-c0872634b985" />  
例如A3环境，单节点tp-size=16, 则554/16 = 34，dram_size设成30GB

## 测试
### 精度测试
使用evalscope或aisbench测试即可

### 使用benchserving压测，触发L1 cache驱逐到L2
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
  --gsp-system-prompt-len 28800 \
  --gsp-question-len 3200 \
  --gsp-output-len 1024 \
  --max-concurrency 32 \
  --random-range-ratio 1 \
  --seed 100 \
  --model $MODEL_PATH \
  --tokenizer $MODEL_PATH \
  --warmup-requests 16 \
  --cache-report 
```

### 针对不同模型做精准测试，L1/L2/L3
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
  --hicache-io-backend kernel_ascend

Select the model profile with the HICACHE_TEST_MODEL env var (default
"qwen3.6-hybrid-mamba"):

    HICACHE_TEST_MODEL=deepseek-v4 python3 test_npu_hicache_npu_memcache.py

Everything model-specific lives in MODEL_PRESETS below; the shared server
knobs are the constants right above it. Per-model behaviours covered:

1. Cacheable-prefix alignment. The radix cache is a UnifiedRadixCache whose
   effective cache length is floored by the stateful sidecar component:
   - qwen3.6-hybrid-mamba: the Mamba checkpoint grid (mamba_track_interval)
     floors a 3200-token prompt to 3072 tokens (24 device pages).
   - deepseek-v4: the c128 sparse-attention sidecar groups 128 * c128_page_size
     (= 2048) tokens, flooring a 3200-token prompt to 2048 tokens (16 pages).
   `_prime_on_device` asserts the exact aligned length, so a wrong
   `cache_align_tokens` in the profile fails fast.

2. Commit lag (mamba only). A node only matches when its FULL pages AND its
   sidecar state are resident. Under the mamba profile the checkpoint of a
   finished request is committed to the radix node only in that request's
   closing event round, which the NEXT request's prefix match has already
   passed, so a fresh prefix needs TWO priming requests and reports its first
   device hit only on the THIRD request. Verified identical under
   SGLANG_NPU_HICACHE_MAMBA_IO=sync and =async: that env var only selects the
   device<->host state-copy operator, not the commit/match ordering.
   Pure-attention profiles (deepseek-v4) commit synchronously: the repeat
   already hits on the second request.

3. Prompt distribution matters for the equality checks (mamba only). Full
   prefill and checkpoint replay are not bit-identical in bf16 on the Ascend
   kernels, so greedy decoding of out-of-distribution random token ids
   (where every token is a near-tie) frequently flips after a load-back. The
   prompts here are therefore 3200-token windows of real natural language
   tokenized through the server, on which greedy decoding is stable and every
   load-back reproduces the resident output exactly. Pure-attention profiles
   copy KV bit-exactly and do not need natural text, but all profiles use it
   alike for uniformity.

4. Capacity. The L1 pool holds the base prefix plus N unique pressure peers.
   Eviction is driven by the SMALLEST sub-pool, not the FULL pool. The mamba
   profile only has the 512-page FULL pool (threshold: 20 peers; 22/17
   measured on hardware). deepseek-v4 is a FULL+SWA+C4+C128 four-pool model
   where SWA = full * swa_full_tokens_ratio (~0.2-0.25, i.e. ~102-128 pages)
   is the bottleneck: every peer parks ~25 SWA pages (window >= prompt), so
   eviction starts at just 3 peers. The deepseek-v4 counts below are
   measured on hardware (65536 FULL pool); re-measure if SWA sizing or the
   pool budget changes.
"""

import os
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

# ---------------------------------------------------------------------------
# Shared server knobs — must match the launch script of the server under test.
# ---------------------------------------------------------------------------
URL_FOR_TEST = os.environ.get("HICACHE_TEST_URL", "http://127.0.0.1:8869")
PAGE_SIZE = 128  # --page-size
PROMPT_LEN = 3200  # pressure prompt length in tokens
MAX_TOTAL_TOKENS = 65536  # --max-total-tokens (L1 device KV pool)

# ---------------------------------------------------------------------------
# Per-model profiles — the ONLY block to touch when porting to a new model.
#
# cache_align_tokens      granularity that floors the cacheable prefix via the
#                         stateful sidecar component (mamba checkpoint grid /
#                         c128 sidecar group 128*c128_page_size).
#                         expected cached len = PROMPT_LEN // this * this.
# prime_requests          requests sent before asserting a device hit:
#                         3 for mamba (commit lag), 2 for pure attention.
# commit_lag              True if the sidecar commit lags one event round
#                         (mamba); drives the warm-request assertions.
# pressure_peers_evict    unique pressure prompts for the L2 eviction case;
#                         must push the base prefix out of the L1 pool.
# pressure_peers_l1_only  unique pressure prompts for the L1-only case; must
#                         leave the base prefix inside the L1 pool.
#                         Both counts are measured on hardware per model: the
#                         eviction threshold is set by the smallest KV sub-pool
#                         (FULL for mamba, SWA for deepseek-v4), not by the
#                         FULL pool alone.
# ---------------------------------------------------------------------------
MODEL_PRESETS = {
    "qwen3.6-hybrid-mamba": dict(
        cache_align_tokens=256,  # mamba_track_interval grid
        prime_requests=3,
        commit_lag=True,
        pressure_peers_evict=22,  # measured: eviction starts at 20 peers
        pressure_peers_l1_only=17,  # measured: 19 peers stay on L1
    ),
    "deepseek-v4": dict(
        cache_align_tokens=2048,  # c128 sidecar: 128 * c128_page_size(16)
        prime_requests=2,
        commit_lag=False,
        pressure_peers_evict=4,  # measured: eviction starts at 3 peers (SWA pool)
        pressure_peers_l1_only=2,  # measured: 2 peers stay on L1 (no margin)
    ),
    "glm5.2-dsa": dict(
        # GlmMoeDsaForCausalLM (MLA+DSA): tree cache has the FULL component
        # only (no mamba/c128 sidecar), so the cached prefix is page-aligned
        # with no extra flooring and the repeat hits on the second request.
        cache_align_tokens=128,
        prime_requests=2,
        commit_lag=False,
        # Computed from the single MLA pool (512 pages, 25-page peers ->
        # threshold ~19-20); same numbers as the mamba profile by geometry,
        # not yet calibrated on hardware.
        pressure_peers_evict=22,
        pressure_peers_l1_only=17,
    ),
    "kimi-k3-kda": dict(
        # KimiK3 (MLA + KDA linear attention): mambaish via kimi_linear_config
        # (hybrid_arch.py), so the radix cache carries the MAMBA component —
        # same commit-lag timing (hit on the 3rd request) and checkpoint-grid
        # flooring as the Qwen hybrid profile. KDA chunk is the FLA 64, so
        # grid = lcm(64->128, page 128, track_interval 256) = 256.
        cache_align_tokens=256,
        prime_requests=3,
        commit_lag=True,
        # Computed: single FULL MLA pool (512 pages, 24-page peers ->
        # threshold ~20); not yet calibrated on hardware.
        pressure_peers_evict=22,
        pressure_peers_l1_only=17,
    ),
}

MODEL_NAME = os.environ.get("HICACHE_TEST_MODEL", "qwen3.6-hybrid-mamba")

# Natural-language corpus, sized dynamically in _build_prompts to cover
# base + pressure peers as disjoint PROMPT_LEN-token windows.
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


class TestNPUHiCache(CustomTestCase):
    """Exercise L2/L3 load-back on NPU across model profiles."""

    page_size = PAGE_SIZE
    prompt_len = PROMPT_LEN
    # L1 device KV pool size, must match the server's --max-total-tokens.
    # 65536 tokens / 128 tokens per page = 512 device pages.
    max_total_tokens = MAX_TOTAL_TOKENS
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

        preset = MODEL_PRESETS[MODEL_NAME]
        cls.model_name = MODEL_NAME
        cls.cache_align_tokens = preset["cache_align_tokens"]
        cls.prime_requests = preset["prime_requests"]
        cls.commit_lag = preset["commit_lag"]
        cls.pressure_peers_evict = preset["pressure_peers_evict"]
        cls.pressure_peers_l1_only = preset["pressure_peers_l1_only"]
        # Cacheable prefix of one prompt after sidecar alignment, and the
        # device pages each cached peer parks in the L1 pool.
        cls.expected_cached_len = (
            cls.prompt_len // cls.cache_align_tokens * cls.cache_align_tokens
        )
        cls.peer_pages = cls.expected_cached_len // cls.page_size

        _flush_cache(cls.base_url)
        cls._clear_storage_backend()
        cls.prompts = cls._build_prompts()

    @classmethod
    def _build_prompts(cls):
        """Tokenize one natural-language corpus and slice it into disjoint
        prompt_len-token windows: prompts[0] is the base prefix, the rest are
        unique pressure prompts. The corpus is sized dynamically to cover
        base + pressure_peers_evict windows."""
        probe = requests.post(
            f"{cls.base_url}/tokenize", json={"prompt": _CORPUS_PARAGRAPH},
            timeout=60,
        )
        probe.raise_for_status()
        tokens_per_para = len(probe.json()["tokens"])

        need = 1 + cls.pressure_peers_evict
        min_tokens = need * cls.prompt_len
        # Tokenizer merges across paragraph boundaries, so the estimate can
        # fall slightly short; grow the corpus until it covers the need.
        repeats = -(-min_tokens // tokens_per_para)
        while True:
            resp = requests.post(
                f"{cls.base_url}/tokenize",
                json={"prompt": _CORPUS_PARAGRAPH * repeats},
                timeout=120,
            )
            resp.raise_for_status()
            token_ids = resp.json()["tokens"]
            if len(token_ids) >= min_tokens:
                break
            repeats += max(1, repeats // 16)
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

        Mamba profiles: the sidecar checkpoint of a finished request lands
        one event round after the next request's prefix match, so
        prime_requests (3) are required before the device hit shows up.
        Pure-attention profiles commit synchronously and hit on the second
        request (prime_requests = 2, one spare round).
        """
        for _ in range(self.prime_requests - 1):
            self._generate_one(base_prompt, max_new_tokens=16)
        resident = self._generate_one(base_prompt, max_new_tokens=16)
        cached, device, host, storage = self._tier_details(resident["meta_info"])
        print(f"[prime] cached={cached} device={device} host={host} storage={storage}")
        self.assertEqual(
            cached,
            self.expected_cached_len,
            f"Cacheable prefix {cached} != expected {self.expected_cached_len} "
            f"(prompt_len={self.prompt_len} aligned to "
            f"{self.cache_align_tokens}); check cache_align_tokens of the "
            f"'{self.model_name}' profile",
        )
        self.assertGreater(
            device,
            0,
            "Base prefix did not become device-resident after the priming "
            f"requests: {resident['meta_info']}",
        )
        self.assertEqual(host, 0, f"Unexpected L2 contribution while priming: {resident['meta_info']}")
        self.assertEqual(storage, 0, f"Unexpected L3 contribution while priming: {resident['meta_info']}")
        return resident

    def test_npu_restores_from_l2(
        self,
        pressure_prompts_num=None,
        expect_evict: bool = True,
    ):
        """L2 evict and restore test"""
        if pressure_prompts_num is None:
            pressure_prompts_num = self.pressure_peers_evict
        base_prompt = self.prompts[0]
        pressure_prompts = self.prompts[1 : 1 + pressure_prompts_num]

        _flush_cache(self.base_url)

        # The priming rounds absorb the mamba sidecar commit lag (profiles
        # without it simply run one spare round); the final priming request
        # is the reference served entirely from L1 device.
        first = self._prime_on_device(base_prompt)

        # Fill the L1 pool ({self.max_total_tokens // self.page_size} pages)
        # with unique pressure prompts and evict the oldest prefix
        # (base_prompt) to the host tier. After sidecar alignment each cached
        # peer parks self.peer_pages device pages; the eviction pressure
        # count comes from the model profile.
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
                f"got cached_tokens_details={meta_info.get('cached_tokens_details')}. "
                "If it stayed on L1, raise pressure_peers_evict for this profile.",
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
                f"got cached_tokens_details={meta_info.get('cached_tokens_details')}. "
                "If it was evicted, lower pressure_peers_l1_only for this profile.",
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
        # pressure_peers_l1_only leaves the base prefix comfortably inside
        # the L1 pool (per-profile value, see MODEL_PRESETS), so it is never
        # demoted to the host tier.
        self.test_npu_restores_from_l2(
            pressure_prompts_num=self.pressure_peers_l1_only, expect_evict=False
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

        # The second request is the "warm" request that starts the
        # L1 -> L2 -> L3 write-through. Under mamba profiles its checkpoint
        # is not matchable yet (the commit lands one event round later), so
        # it still reports zero cached tokens; under pure-attention profiles
        # it is already a device hit.
        warm = self._generate_one(base_prompt, max_new_tokens=16)
        warm_cached, warm_device, _, _ = self._tier_details(warm["meta_info"])
        print(f"[L3][2] warm_meta.cached_tokens_details={warm['meta_info'].get('cached_tokens_details')}")
        if self.commit_lag:
            self.assertEqual(
                warm_cached,
                0,
                "Mamba profiles report the first device hit only on the "
                f"third request; got cached_tokens={warm_cached}",
            )
        else:
            self.assertGreater(
                warm_device,
                0,
                "Pure-attention profiles should hit on the second request; "
                f"got cached_tokens_details={warm['meta_info'].get('cached_tokens_details')}",
            )

        # The third request is a device hit for every profile and is used as
        # the deterministic-output reference below (mamba full-prefill and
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