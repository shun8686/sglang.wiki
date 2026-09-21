# 服务启动参数 - A3
```shell
#!/bin/bash

MODEL_PATH="${MODEL_PATH:-/root/.cache/modelscope/hub/models/Eco-Tech/GLM-5.2-w8a8}"
NODE_IPS=(
  "192.168.0.1"
  "192.168.0.2"
)
MASTER_IP="${NODE_IPS[0]}"

detect_nic() {
    local nic
    nic=$(awk '
        function is_virtual(name) {
            return name ~ /^(lo|docker|tunl|cali|veth|br-|virbr|kube-|flannel|weave|cilium)/
        }
        NR > 2 {
            split($1, a, ":"); ifname = a[1]
            if (!is_virtual(ifname)) traffic[ifname] = $2 + $10
        }
        END {
            best = ""; bestv = -1
            for (i in traffic) if (traffic[i] > bestv) { best = i; bestv = traffic[i] }
            if (best != "") print best
        }' /proc/net/dev 2>/dev/null || true)
    echo "${nic:-lo}"
}
NIC_NAME="${NIC_NAME:-$(detect_nic)}"

# ========================= 环境变量 (node_envs) =========================
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export STREAMS_PER_DEVICE="32"
export SGLANG_SET_CPU_AFFINITY="1"
export SGLANG_ENABLE_SPEC_V2="1"
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="1"
export DEEPEP_HCCL_BUFFSIZE="2500"
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ="1"
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS="1024"
export DEEPEP_NORMAL_LONG_SEQ_ROUND="72"
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="32"
export DEEPEP_HYBRID_DEPLOYMENT="1"
export DEEP_NORMAL_MODE_USE_INT8_QUANT="1"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"

# ========================= 启动 sglang 服务 =========================
python3 -m sglang.launch_server \
    --model "${MODEL_PATH}" \
    --host "${POD_IP}" \
    --port "${PORT}" \
    --attention-backend ascend \
    --device npu \
    --tp-size 32 \
    --nnodes 2 \
    --dp-size 8 \
    --enable-dp-attention \
    --chunked-prefill-size 65536 \
    --max-prefill-tokens 280000 \
    --trust-remote-code \
    --mem-fraction-static 0.76 \
    --context-length 135000 \
    --served-model-name glm-5.2-w8a8 \
    --cuda-graph-max-bs-decode 4 \
    --max-running-requests 32 \
    --quantization modelslim \
    --moe-a2a-backend deepep \
    --deepep-mode auto \
    --disable-shared-experts-fusion \
    --load-balance-method round_robin \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --enable-metrics \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --speculative-draft-model-quantization unquant \
    --dist-init-addr "${MASTER_IP}:5000" \
    --node-rank "${NODE_RANK}"

```