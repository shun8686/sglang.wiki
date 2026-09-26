# 服务启动参数 - A3

如下配置在蓝区4机（209 212 216 217）可以拉起来，B072
```
#!/bin/bash

set -o pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
mkdir -p logs || exit 1
export PYTHONUNBUFFERED=1
export SGLANG_DEBUG_NPU_BATCH_TIMING="${SGLANG_DEBUG_NPU_BATCH_TIMING:-1}"
export SGLANG_LOG_FORWARD_ITERS="${SGLANG_LOG_FORWARD_ITERS:-1}"
export SGLANG_LOG_MS="${SGLANG_LOG_MS:-1}"

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=10
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

MODEL_PATH=/home/weights/Kimi-K3-w4a8-int-moe
DRAFT_MODEL_PATH=/home/weights/Kimi-K3-DSpark
CUDA_GRAPH_BS="${CUDA_GRAPH_BS:-2 4 8 12 16}"

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY

# Discard inherited code overrides before CANN restores its Python dependencies.
unset PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# profiling
# export SGLANG_NPU_PROFILING=1
export SGLANG_NPU_PROFILING_BS=4
export SGLANG_NPU_PROFILING_PATH="/home/hanwlax/workspace/progress/kimi_k3/profiling"

# A/B
export SGLANG_NPU_USE_FUSED_KDA_EXTEND=1  # 1 means new ops, 0 means old correct ops (for ascendC correctness, local changes), accurracy regressionon A3 (ascencC kda prefill)

# MXFP8 quant (for A5)
export SGLANG_NPU_MOE_SITU_MXFP8_FUSED=0

# fias v2
export SGLANG_NPU_USE_FIAS_V2_BSND=0  # v2 has accpect len regression, need to be fixed

# Experts fine-grained dual stream
export SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM=0

# PYTHONPATH
CODEPATH="/home/hanwlax/test-codes/k3"
SGLANG_PATH="${CODEPATH}/sglang-nz/python"
KERNEL_PATH="${CODEPATH}/sgl-kernel-npu/python/sgl_kernel_npu"
#export PYTHONPATH="${SGLANG_PATH}${KERNEL_PATH:+:${KERNEL_PATH}}${PYTHONPATH:+:${PYTHONPATH}}"

export TRITON_CACHE_DIR="/root/.cache/sglang/triton"

D_IP=('192.168.25.209' '192.168.25.212' '192.168.25.216' '192.168.25.217')
LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

for i in "${!D_IP[@]}";
do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]];
    then
        echo "Mixed -> ${D_IP[$i]}"

        export SGLANG_SET_CPU_AFFINITY=1
        export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
        export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
        export SGLANG_K3_SHARED_EXPERTS_ATTN_TP=1
        export SGLANG_K3_DENSE_MLP_ATTN_TP=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
        export SGLANG_ENABLE_SPEC_V2=1
        export SGLANG_RAGGED_VERIFY_MODE=static
        export SGLANG_DSPARK_FOLDED_PROPOSAL=0
        export SGLANG_DSPARK_FOLDED_SAMPLING=0
        export SGLANG_DSPARK_STACKED_CTX_KV=0
        export SGLANG_DSPARK_EMBED_IN_GRAPH=0
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_SOCKET_IFNAME=enp196s0f0
        export GLOO_SOCKET_IFNAME=enp196s0f0
        export STREAMS_PER_DEVICE=32
        export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
        export HCCL_BUFFSIZE=2000
        export DEEPEP_NORMAL_LONG_SEQ_ROUND=64
        export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=512
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=200
        export DEEPEP_HCCL_BUFFSIZE=1800

        unset ASCEND_CUSTOM_OPP_PATH
        unset SGLANG_NPU_FUSED_MOE_MODE
        unset ENABLE_PROFILING
        unset SGLANG_K3_TRACE_STATE_FILE
        unset SGLANG_K3_TRACE_HIDDEN_FILE
        unset ASCEND_RT_VISIBLE_DEVICES
        unset ASCEND_LAUNCH_BLOCKING

        sglang serve \
            --model-loader-extra-config '{"enable_multithread_load": true}' \
            --dist-init-addr 192.168.25.209:5000 --nnodes 4 --node-rank $i \
            --model-path $MODEL_PATH \
            --tokenizer-path $MODEL_PATH \
            --trust-remote-code \
            --attention-backend ascend \
            --device npu \
            --quantization modelslim \
            --mamba-ssm-dtype bfloat16 \
            --dtype bfloat16 \
            --tp-size 64 \
            --enable-dp-attention --dp-size 4 --enable-dp-lm-head \
            --mem-fraction-static 0.75 \
            --max-total-tokens 250000 \
            --max-mamba-cache-size 240 \
            --chunked-prefill-size 20480 \
            --cuda-graph-bs-decode $CUDA_GRAPH_BS \
            --reasoning-parser kimi_k3 \
            --max-running-requests 64 \
            --host 0.0.0.0 \
            --port 30000 \
            --moe-a2a-backend deepep \
            --enable-shared-experts-attn-tp \
            --enable-dense-mlp-attn-tp \
            --deepep-mode auto \
            --speculative-draft-model-quantization unquant \
            --speculative-algorithm DSPARK \
            --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
            --speculative-dspark-block-size 7 \
            --speculative-draft-attention-backend ascend \
            --speculative-eagle-topk 1 \
            --enable-hierarchical-cache \
            --hicache-io-backend kernel_ascend \
            --enable-cache-report \
            --hicache-ratio 2 \
            --hicache-write-policy write_through \
            --hicache-storage-backend npu_memcache \
            --hicache-storage-backend-extra-config '{"meta_service_url":"tcp://192.168.25.209:5007", "config_store_url":"tcp://192.168.25.209:6007", "log_level":"info", "world_size":256, "protocol": "device_sdma", "dram_size": "1GB"}' \
            --watchdog-timeout 9000  2>&1 | tee "logs/run_32p_mix_$(date +%Y-%m-%d_%H-%M-%S).log"

        exit "${PIPESTATUS[0]}"
    fi
done

exit 1

```

# 服务启动参数 - A3 - 极光

```
#!/bin/bash

pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true

export SGLANG_NPU_HICACHE_MAMBA_IO=async

export PYTHONUNBUFFERED=1
export SGLANG_DEBUG_NPU_BATCH_TIMING=1
export SGLANG_LOG_FORWARD_ITERS=1
export SGLANG_LOG_MS=1

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=10
sysctl -w kernel.numa_balancing=0
# sysctl -w kernel.sched_migration_cost_ns=50000

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY

# Discard inherited code overrides before CANN restores its Python dependencies.
unset PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# A/B
export SGLANG_NPU_USE_FUSED_KDA_EXTEND=0  # 1 means new ops, 0 means old correct ops (for ascendC correctness, local changes), accurracy regressionon A3 (ascencC kda prefill)

# MXFP8 quant (for A5)
export SGLANG_NPU_MOE_SITU_MXFP8_FUSED=0

# fias v2
export SGLANG_NPU_USE_FIAS_V2_BSND=0  # v2 has accpect len regression, need to be fixed

# Experts fine-grained dual stream
export SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM=0

export TRITON_CACHE_DIR="/root/.cache/sglang/triton"

export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_K3_SHARED_EXPERTS_ATTN_TP=1
export SGLANG_K3_DENSE_MLP_ATTN_TP=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FOLDED_PROPOSAL=0
export SGLANG_DSPARK_FOLDED_SAMPLING=0
export SGLANG_DSPARK_STACKED_CTX_KV=0
export SGLANG_DSPARK_EMBED_IN_GRAPH=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export HCCL_BUFFSIZE=2000
export DEEPEP_NORMAL_LONG_SEQ_ROUND=64
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=512
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=200
export DEEPEP_HCCL_BUFFSIZE=1800

unset ASCEND_CUSTOM_OPP_PATH
unset SGLANG_NPU_FUSED_MOE_MODE
unset ENABLE_PROFILING
unset SGLANG_K3_TRACE_STATE_FILE
unset SGLANG_K3_TRACE_HIDDEN_FILE
unset ASCEND_LAUNCH_BLOCKING

python3 -m sglang.launch_server \
	--max-total-tokens 65536 \
	--chunked-prefill-size 65536 \
	--model-path /home/weights/Kimi-K3-W4A8 \
	--tokenizer-path /home/weights/Kimi-K3-W4A8 \
	--model-loader-extra-config '{"enable_multithread_load": true}' \
	--trust-remote-code \
	--attention-backend ascend \
	--device npu \
	--quantization modelslim \
	--mamba-ssm-dtype bfloat16 \
	--dtype bfloat16 \
	--tp-size 64 \
	--enable-dp-attention --dp-size 4 --enable-dp-lm-head \
	--enable-shared-experts-attn-tp --enable-dense-mlp-attn-tp \
	--mem-fraction-static 0.75 \
	--max-mamba-cache-size 240 \
	--cuda-graph-bs-decode 2 4 8 12 16 \
	--reasoning-parser kimi_k3 \
	--max-running-requests 64 \
	--moe-a2a-backend deepep \
	--enable-shared-experts-attn-tp \
	--enable-dense-mlp-attn-tp \
	--cuda-graph-backend-decode disabled \
	--deepep-mode auto \
	--watchdog-timeout 9000 \
	--enable-hierarchical-cache \
	--hicache-io-backend kernel_ascend \
	--enable-cache-report \
	--hicache-ratio 2 \
	--hicache-write-policy write_through \
	--hicache-storage-backend npu_memcache \
	--hicache-storage-backend-extra-config '{"meta_service_url":"tcp://80.5.17.37:5007", "config_store_url":"tcp://80.5.17.37:6007", "log_level":"info", "world_size":256, "protocol": "device_sdma", "dram_size": "1GB"}'

```
# A5 - 原始
该脚本在B072的执行情况：
1）开启L3服务启动报错
2）只开L2服务可以启动，但跑benchserving会挂掉
```shell
#!/bin/bash

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=10
sysctl -w kernel.numa_balancing=0
# 下面这行若内核不支持可注释掉，或加判断
sysctl -w kernel.sched_migration_cost_ns=50000 2>/dev/null || true
export SGLANG_SET_CPU_AFFINITY=1
# export TRITON_ALL_BLOCKS_PARALLEL=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
#MODEL_PATH=/mnt/share/z00842572/k3-official
MODEL_PATH=/mnt/share/recipes/kimi/kimi_k3_27
DRAFT_MODEL_PATH=/mnt/share/recipes/kimi/RadixArk-Kimi-K3-DSpark

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_K3_SHARED_EXPERTS_ATTN_TP=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FOLDED_PROPOSAL=0
export SGLANG_DSPARK_FOLDED_SAMPLING=0
export SGLANG_DSPARK_STACKED_CTX_KV=0
export SGLANG_DSPARK_EMBED_IN_GRAPH=0

# use fias v2
export SGLANG_NPU_USE_FIAS_V2_BSND=1

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32

export DEEP_NORMAL_MODE_USE_INT8_QUANT=0
#source /home/z00842572/CANN/cann/set_env.sh
#source /home/z00842572/CANN/nnal/atb/set_env.sh

#export ASCEND_LAUNCH_BLOCKING=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64
export DEEPEP_HCCL_BUFFSIZE=1200
export HCCL_OP_EXPANSION_MODE=AIV

export ASCEND_USE_FIA=1
export SGLANG_W4A8_MXFP4_MOE=1
#export DEEP_USE_MODE="alltoall"

export SGLANG_TORCH_PROFILER_DIR="./sglang_profile/"
export SGLANG_PROFILE_WITH_STACK=False
export SGLANG_K3_SHARED_EXPERTS_ATTN_TP=1
#export PYTHONPATH=/mnt/share/hanwlax/sglang/python:$PYTHONPATH
#export PYTHONPATH=/mnt/share/z00842572/0828/sglang/python:$PYTHONPATH
#export PYTHONPATH=/mnt/share/z00842572/ci_sglang/python:$PYTHONPATH
# export SGLANG_DSPARK_DEBUG_TRACE=${SGLANG_DSPARK_DEBUG_TRACE:-1}

# 定义 Decode 节点 IP 列表（4 机）
D_IP=('141.61.94.103' '141.61.94.111' '141.61.94.107' '141.61.94.139')

# 获取本机所有 IP 地址
LOCAL_IPS=$(hostname -I 2>/dev/null)

# 标记是否匹配
MATCHED=0

# 检查是否属于 Decode 节点
for i in "${!D_IP[@]}"; do
    for ip in $LOCAL_IPS; do
        if [[ "$ip" == "${D_IP[$i]}" ]]; then
            MATCHED=1
            echo "Decode -> ${D_IP[$i]} (node-rank $i)"

            # 设置网络接口环境变量
            export HCCL_SOCKET_IFNAME=enp35s0f2
            export GLOO_SOCKET_IFNAME=data0.173

            # 启动服务
            sglang serve \
                --model-loader-extra-config '{"enable_multithread_load": true}' \
                --dist-init-addr ${D_IP[0]}:5000 --nnodes 4 --node-rank $i \
                --model-path $MODEL_PATH \
                --tokenizer-path $MODEL_PATH \
                --trust-remote-code \
                --attention-backend ascend \
                --device npu \
                --dtype bfloat16 \
                --mamba-ssm-dtype bfloat16 \
                --tp-size 32 \
                --enable-dp-attention \
                --dp-size 1 \
                --enable-dp-lm-head \
                --max-mamba-cache-size 160 \
                --mem-fraction-static 0.9 \
                --chunked-prefill-size 2048 \
                --cuda-graph-bs-decode 8 16 32 \
                --max-running-requests 32 \
                --host 0.0.0.0 \
                --port 30000 \
                --max-total-tokens 200000 \
                --enable-shared-experts-attn-tp \
                --enable-dense-mlp-attn-tp \
                --moe-a2a-backend deepep \
                --deepep-mode auto \
                --speculative-algorithm DSPARK \
                --speculative-draft-model-path $DRAFT_MODEL_PATH \
                --speculative-draft-model-quantization unquant \
                --speculative-dspark-block-size 7 \
                --speculative-draft-attention-backend ascend \
                --linear-attn-verify-backend triton \
                --speculative-eagle-topk 1 \
                --watchdog-timeout 9000 \
                --enable-hierarchical-cache \
                --hicache-io-backend kernel_ascend \
                --enable-cache-report \
                --hicache-ratio 2 \
                --hicache-write-policy write_through \
                --hicache-storage-backend npu_memcache \
                --hicache-storage-backend-extra-config '{"meta_service_url":"tcp://141.61.94.103:5007", "config_store_url":"tcp://141.61.94.103:6007", "log_level":"info", "world_size":256, "protocol": "device_urma", "dram_size": "1GB"}' \
                2>&1 | tee "logs/run32p_$(date +%Y-%m-%d_%H-%M-%S).log" "logs/run32p_latest.log"

            exit 0   # 正常结束（原为 exit 1，改为 0 表示成功）
        fi
    done
done

# 如果没有匹配任何 IP，则报错退出
if [ $MATCHED -eq 0 ]; then
    echo "Error: Local IP ($LOCAL_IPS) not found in D_IP list."
    exit 1
fi

```
# A5 - 极光
极光拉不起来，GLOO错误，自动识别的网卡是enp35s0f2，手动测试用的data0.173
```shell

```