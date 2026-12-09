```shell
#!/bin/bash
# 场景专用启动脚本。场景 128K/1K，目标稳态平均 TPOT < 20 ms。
# 在已有 B060 容器内，进入本目录后执行
#   bash ./start_128k1k_tpot20.sh
#   MODEL_PATH=/path/to/model PORT=32819 bash ./start_128k1k_tpot20.sh
# 后台启动
#   nohup bash ./start_128k1k_tpot20.sh > ./server.log 2>&1 &
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
SCENE=128k1k_tpot20
source "$ROOT/lib/env.sh"

test -r "$MODEL_PATH/config.json" || { echo "找不到模型配置 $MODEL_PATH/config.json" >&2; exit 1; }
python3 "$ROOT/lib/runtime.py"
mkdir -p "$RESULT_ROOT"
if [ ! -s "$ADMIN_KEY_FILE" ]; then
  key_tmp="$(mktemp "$RESULT_ROOT/.admin-key.XXXXXX")"
  python3 -c 'import secrets; print(secrets.token_hex(32))' > "$key_tmp"
  mv "$key_tmp" "$ADMIN_KEY_FILE"
fi

# Ascend、HCCL 和 SGLang 环境
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export TRANSFORMERS_VERBOSITY=error
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export SGLANG_SET_CPU_AFFINITY=1
export TASK_QUEUE_ENABLE=1
export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export HCCL_BUFFSIZE=400
export DEEPEP_HCCL_BUFFSIZE=1800
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_DSV4_NATIVE_ATTN=0
export SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1
export SGLANG_COMPRESSOR_DECODE_USE_TRITON=1
export SGLANG_OPT_USE_HC_TRITON=0
export SGLANG_OPT_USE_HC_TILELANG=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DSV4_GRAPH_MAX_SEQ=139264
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-61800}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=96
export PYTHONPATH="$ROOT/runtime/phase2/packed-v2:${PYTHONPATH:-}"
export PYTHONPATH="$ROOT/runtime/phase3:${PYTHONPATH:-}"
export PYTHONPATH="$ROOT/runtime/migration-212:$ROOT/runtime/phase9:$ROOT/runtime/phase8:${PYTHONPATH:-}"

export PURE_D_ATTENTION=phase6/ascend_dsv4_backend_hot_paged.py
export PYTHONPATH="$ROOT/lib/overlay:$SGLANG_PATH:$PYTHONPATH"
python3 -c 'from sitecustomize import validate_overlay; validate_overlay()'

# 单机纯 D 启动配置，实测补批间隔由对应压测脚本设置
cd "$SGLANG_PATH/.."
exec python3 -u -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name dsv4 \
  --host 127.0.0.1 \
  --admin-api-key "$(cat "$ADMIN_KEY_FILE")" \
  --port "$PORT" \
  --tp-size 16 \
  --page-size 128 \
  --trust-remote-code \
  --device npu \
  --attention-backend dsv4 \
  --attn-dp-size 16 \
  --enable-dp-lm-head \
  --watchdog-timeout 1200 \
  --max-running-requests 256 \
  --mem-fraction-static 0.87 \
  --max-total-tokens 159744 \
  --swa-full-tokens-ratio 0.275 \
  --max-prefill-tokens 131072 \
  --chunked-prefill-size 4096 \
  --context-length 139264 \
  --kv-cache-dtype auto \
  --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"],"quantization_config":null}' \
  --reasoning-parser deepseek-v4 \
  --language-model-only \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op"}' \
  --speculative-moe-a2a-backend ascend_ops \
  --deepep-mode auto \
  --disable-shared-experts-fusion \
  --enable-metrics \
  --enable-cache-report \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "$MODEL_PATH" \
  --speculative-draft-model-quantization modelslim \
  --speculative-draft-attention-backend ascend \
  --speculative-num-draft-tokens 6 \
  --speculative-dspark-block-size 5 \
  --prefill-decode-interval 25 \
  --cuda-graph-bs-decode 1 4 8 12 16 \
  --tokenizer-worker-num 4
```