# A5 - 双机PD Mooncake
拿GLM-5.2-W4A8C8-A5单机脚本自行修改得到
```
#!/bin/bash

# ===== Model Config =====
MODEL_PATH=/mnt/share/GLM-5.2-W4A8C8-A5-0731-copy
#MODEL_PATH=/mnt/share/weights/GLM-5.2-W4A8C8-A5-0731

export GLOO_SOCKET_IFNAME=data0.3001

# Prefill 节点
P_IPS=(
  "141.61.81.110"
)
P_IFS=(
  "enp34s0f1"
)

# Decode 节点
D_IPS=(
  "141.61.81.109"
)
D_IFS=(
  "enp34s0f1"
)

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
export SGLANG_SET_CPU_AFFINITY=1

export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=300
export HCCL_BUFFSIZE=2048
export HCCL_OP_EXPANSION_MODE=""AIV""
export HCCL_INTRA_PCIE_ENABLE=1
export HCCL_INTRA_ROCE_ENABLE=0

export ACL_DEVICE_SYNC_TIMEOUT=300

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export STREAMS_PER_DEVICE=32

export ASCEND_USE_FIA=1
export SGLANG_NPU_USE_MLAPO=0
export SGLANG_ENABLE_SPEC_V2=1

export TRANSFORMERS_VERBOSITY=error

export HCCL_HOST_SOCKET_PORT_RANGE=auto

export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}

# ================================================================

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

# ===== Auto-detect node by matching local IPs ==================
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MC_USE_TENT=1
export MF_PROTOCOL=device_urma
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

# ===== 按节点 IP 动态生成 memfabric TENT 配置 ===================
gen_tent_conf() {
  local ip="$1"
  local conf="$ROOT/memfabric_tent_${ip}.json"
  cat > "${conf}" <<EOF
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "${ip}",
  "rpc_server_port": 0,
  "log_level": "info",
  "transports": {
    "memfabric": {"enable": true},
    "ascend_direct": {"enable": false},
    "rdma": {"enable": false},
    "tcp": {"enable": false},
    "shm": {"enable": false},
    "gds": {"enable": false},
    "hp_tcp": {"enable": false},
    "fabric": {"enable": false},
    "mnnvl": {"enable": false},
    "nvlink": {"enable": false}
  },
  "policy": [{
    "name": "default_memory",
    "segment_type": "memory",
    "transports": ["memfabric"]
  }]
}
EOF
}

# ===== Launch Prefill nodes ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then

    gen_tent_conf "${P_IPS[$i]}"
    export MC_TENT_CONF="$ROOT/memfabric_tent_${P_IPS[$i]}.json"
    echo "MC_TENT_CONF=${MC_TENT_CONF}"

    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"

    echo "========================================"
    echo "Launching Prefill node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${P_DIST_INIT}"
    echo "nnodes          : ${P_NNODES}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "boostrap        : $((8998+$i))"
    echo "========================================"

	python3 -m sglang.launch_server --model-path ${MODEL_PATH} \
		--served-model-name glm52 \
		--host 0.0.0.0 \
		--port 30000 \
		--nnodes ${P_NNODES} \
		--node-rank ${i} \
		--dist-init-addr ${P_DIST_INIT} \
		--disaggregation-mode prefill \
		--disaggregation-transfer-backend mooncake \
		--disaggregation-bootstrap-port 8998 \
		--tp-size 8 \
		--dp-size 4 \
		--enable-dp-attention \
		--trust-remote-code \
		--attention-backend ascend \
		--device npu \
		--watchdog-timeout 9000 \
		--max-running-requests 120 \
		--mem-fraction-static 0.8 \
		--quantization modelslim \
		--max-prefill-tokens 2048000 \
		--chunked-prefill-size 16384 \
		--enable-metrics \
		--cuda-graph-bs-decode 8 \
		--load-balance-method round_robin \
		--speculative-algorithm EAGLE \
		--speculative-num-steps 4 \
		--speculative-eagle-topk 1 \
		--speculative-num-draft-tokens 5 \
		--speculative-draft-kv-cache-dtype bf16 \
		--kv-cache-dtype "fp8_e4m3" \
		--enable-hierarchical-cache \
		--hicache-io-backend kernel_ascend \
		--enable-cache-report \
		--hicache-size 60 \
    2>&1 | tee sglang_server_prefil_$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done


# ===== Launch Decode nodes =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then

    gen_tent_conf "${D_IPS[$i]}"
    export MC_TENT_CONF="$ROOT/memfabric_tent_${D_IPS[$i]}.json"
    echo "MC_TENT_CONF=${MC_TENT_CONF}"

    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"

    echo "========================================"
    echo "Launching Decode node ${i}"
    echo "node-rank       : ${i}"
    echo "local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}"
    echo "dist-init-addr  : ${D_DIST_INIT}"
    echo "nnodes          : ${D_NNODES}"
    echo "HCCL interface  : ${HCCL_SOCKET_IFNAME}"
    echo "GLOO interface  : ${GLOO_SOCKET_IFNAME}"
    echo "========================================"

    python3 -m sglang.launch_server \
		--served-model-name glm52 --model-path ${MODEL_PATH} \
		--host 0.0.0.0 \
		--port 30000 \
		--nnodes ${P_NNODES} \
		--node-rank ${i} \
		--dist-init-addr ${P_DIST_INIT} \
		--disaggregation-mode decode \
		--disaggregation-transfer-backend mooncake \
		--tp-size 8 \
		--dp-size 4 \
		--enable-dp-attention \
		--trust-remote-code \
		--attention-backend ascend \
		--device npu \
		--watchdog-timeout 9000 \
		--max-running-requests 120 \
		--mem-fraction-static 0.8 \
		--quantization modelslim \
		--max-prefill-tokens 2048000 \
		--chunked-prefill-size 16384 \
		--enable-metrics \
		--cuda-graph-bs-decode 8 \
		--load-balance-method round_robin \
		--speculative-algorithm EAGLE \
		--speculative-num-steps 4 \
		--speculative-eagle-topk 1 \
		--speculative-num-draft-tokens 5 \
		--speculative-draft-kv-cache-dtype bf16 \
		--kv-cache-dtype "fp8_e4m3" \
    2>&1 | tee sglang_server_decode_$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1

# # ===== Router (在独立节点或任一 P/D 节点上手动执行) ============
# python -m sglang_router.launch_router \
#     --pd-disaggregation --policy cache_aware \
#     --prefill http://141.61.81.110:30000 8998\
#     --decode http://141.61.81.109:30000 \
#     --host 141.61.81.110 --port 6699

```