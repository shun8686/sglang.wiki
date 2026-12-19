# 不开L3 - 20261219
128k单前缀性能case
```shell

#!/usr/bin/env bash
# 在 tyj-b069 容器内启动。96 用 prefill，97 用 decode，两端就绪后在 96 用 router。
# P 端同目录需要 balanced_pm_r16.json。服务就绪后用 bench_pm_hot.py 做建链预热。
set +x
set -eo pipefail
umask 077
RUN=/home/t00906307
ROOT=$RUN/glm53-55315-zs-pd-9697
MODEL=/home/weight/GLM-5.3-Flash-w8a8-mxfp8
P_HOST=192.168.45.96; P_PORT=18824
D_HOST=192.168.45.97; D_PORT=18825
R_PORT=8001
SGLANG_REPO=$ROOT/sglang
FLASHKDA_PYTHON=$RUN/flashkda-python
[[ $# -ge 1 && $# -le 2 && "$(cd "$(dirname "$0")" && pwd -P)" == "$ROOT" ]] || { echo "请在 $ROOT 使用 prefill-check / prefill / decode / router"; exit 2; }
cd "$ROOT"
role=$1
# 复现一级单前缀 48/192 时使用默认 base（P40、D160）。48 是客户端并发。
trial=${2:-base}
p_mem=0.68
case "$trial" in
    base) p_run=40; d_run=160 ;;
    40-off|40-on|40-off-78|40-on-78) p_run=80; d_run=160 ;;
    48-off|48-on|48-off-78|48-on-78) p_run=96; d_run=192 ;;
    *) echo "未知对照组 $trial"; exit 2 ;;
esac
if [[ $trial == *-78 ]]; then p_mem=0.78; fi
mode=1
case "$role" in
    prefill-check) role=prefill; mode=check; host=$P_HOST; port=$P_PORT ;;
    prefill) host=$P_HOST; port=$P_PORT ;;
    decode) host=$D_HOST; port=$D_PORT ;;
    router) host=$P_HOST; port=$R_PORT ;;
    *) echo "用法 bash $0 {prefill-check|prefill|decode|router}"; exit 2 ;;
esac
[[ " $(hostname -I) " == *" $host "* ]] || { echo "请在 $host 的容器执行"; exit 2; }
mkdir -p runs
[[ ! -L runs ]]
exec 9>"runs/$role.lock"
flock -n 9 || { echo "$role 尚未退出"; exit 1; }
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,$P_HOST,$D_HOST" NO_PROXY="127.0.0.1,localhost,$P_HOST,$D_HOST"
unset SGLANG_ADMIN_API_KEY OPENAI_API_KEY API_KEY
python3 - "$host" "$port" "$role" <<'PY'
import socket, sys
for p in [int(sys.argv[2])] + ([19003] if sys.argv[3] == "prefill" else []):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((sys.argv[1], p))
PY
log=$ROOT/runs/$role.log
stamp=$(date +%Y%m%d-%H%M%S)-$$
[[ ! -L "$log" && ! -L "runs/$role.pid" ]]
if [[ -f "$log" ]]; then mv "$log" "$ROOT/runs/$role.$stamp.log"; fi
echo "$role PID $$，日志 $log，当前终端保持运行，Ctrl+C 停此角色"
echo $$ > "runs/$role.pid"
exec >>"$log" 2>&1
echo "[ZS] $role $$ $host:$port $stamp trial=$trial"
if [[ $role == router ]]; then
    [[ -x /usr/local/bin/sgl-router ]] || { echo '缺少 /usr/local/bin/sgl-router'; exit 1; }
    exec /usr/local/bin/sgl-router --model-id GLM-5.3-Flash --no-tokenizer \
        --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
        --host "$P_HOST" --port "$R_PORT" --chat-routing legacy --policy round_robin --request-timeout-secs 600
fi
[[ -r "$MODEL/config.json" && -s "$RUN/.admin-key" ]] || { echo "缺少 $MODEL/config.json 或 $RUN/.admin-key"; exit 1; }
# 只清本进程的实验变量。保留容器驱动、设备、网卡和 CANN 环境。
unset SGLANG_ASCEND_FLASH_KDA SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS SGLANG_NPU_GLM53_ZS
unset SGLANG_NPU_PD_POLL_SHM SGLANG_NPU_KPOOL_CP_SCRATCH SGLANG_NPU_KPOOL_FAST_PLAN
unset SGLANG_CP_INTERLEAVE_BLOCK_SIZE SGLANG_NPU_HYBRID_TAIL_TOKENS SGLANG_NPU_GLM53_KDA_MXFP8_MODULES
unset SGLANG_ENABLE_SPEC_V2 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW SGLANG_NPU_USE_MULTI_STREAM
unset SGLANG_DECODE_STATE_FREE_RADIX SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS
unset SGLANG_DISAGG_STAGING_BUFFER SGLANG_NPU_MEGA_MOE_FAST_PREP SGLANG_NPU_CP64_DSA_ONLY
unset MHC1210_TEST SGLANG_LOG_MAMBA_PREFIX_MATCH MOONCAKE_PROTOCOL MC_FORCE_TCP
unset SGLANG_IS_IN_CI ENABLE_PROFILING FLASH_KDA_ARCH SGLANG_OPT_GLM53_KDA_PTPC_MODULES PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
for vendor in customize custom_transformer; do
    v="$ASCEND_OPP_PATH/vendors/$vendor/bin/set_env.bash"
    [[ -r "$v" ]] && source "$v"
done
export HCCL_OP_EXPANSION_MODE=CCU_SCHED SGLANG_NPU_GLM53_ZS_REPORT=1
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
attn_dp=1

case "$role" in
    prefill)
        host=$P_HOST; port=$P_PORT
        chunk=40960; max_running=$p_run; mem_frac=$p_mem
        export SGLANG_NPU_USE_MULTI_STREAM=1
        [[ -d "$FLASHKDA_PYTHON" ]] || { echo "缺少 $FLASHKDA_PYTHON"; exit 1; }
        echo "fd02b9a0efe82484bcbf530ccbeb6f9ad7c93009e3116d3423dca84e3afd7d7a  balanced_pm_r16.json" | sha256sum -c -
        python3 "$ROOT/build_mhc1210.py"
        export PYTHONPATH="$ROOT/runs/mhc1210-efbbe19d:$FLASHKDA_PYTHON:$PYTHONPATH"
        export SGLANG_CP_INTERLEAVE_BLOCK_SIZE=64 SGLANG_NPU_HYBRID_TAIL_TOKENS=13312
        export SGLANG_NPU_KPOOL_FAST_PLAN=1 SGLANG_NPU_GLM53_ZS=1 SGLANG_NPU_KPOOL_CP_SCRATCH="$mode"
        export SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS=1
        echo "[ZS 55315] scratch=$mode PR_CP64=1 FLASH_KDA=1 reuse_slots=1 tail=13312 fast_plan=1"
        export SGLANG_ASCEND_FLASH_KDA=1
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32)
        role_args=(--enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --mamba-track-interval 512
            --ep-num-redundant-experts 16 --init-expert-location "$ROOT/balanced_pm_r16.json"
            --ep-dispatch-algorithm static --hybrid-cache-checkpoints-level 3 --max-mamba-cache-size "$((5 * p_run))")
        moe_cfg='{"prefill":"allgather","decode":"low_latency"}'
        if [[ $trial == *-on || $trial == *-on-78 ]]; then
            moe_cfg='{"prefill":"fused_op","decode":"low_latency","fused_op_max_tokens_per_rank":5120}'
        fi
        ;;
    decode)
        host=$D_HOST; port=$D_PORT
        chunk=16384; max_running=$d_run; mem_frac=0.82
        attn_dp=4
        graph_args=(--cuda-graph-bs-decode 1 2 4 6 8 10 12 16 24 32 40 48 56 64 80 96 112 128)
        export HCCL_IF_BASE_PORT=61010 HCCL_NPU_SOCKET_PORT_RANGE=61010-61020
        export SGLANG_DECODE_STATE_FREE_RADIX=1
        export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
        export SGLANG_ENABLE_SPEC_V2=1 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1 SGLANG_NPU_USE_MULTI_STREAM=1
        role_args=(--disaggregation-decode-enable-radix-cache --max-mamba-cache-size "$d_run")
        moe_cfg='{"prefill":"allgather","decode":"low_latency"}'
        if [[ $trial == *-on || $trial == *-on-78 ]]; then
            moe_cfg='{"prefill":"allgather","decode":"fused_op","fused_op_max_tokens_per_rank":1120}'
        fi
        ;;
esac
export SGLANG_HOST_IP="$host"

# ---- KV 传输：mooncake + memfabric ----
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent MF_PROTOCOL=device_urma
export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'
mf_dir=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))' 2>/dev/null || true)
[[ -n ${mf_dir} && -r "$mf_dir/libmf_smem.so" ]] && export LD_LIBRARY_PATH="$mf_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---- 运行时开关 ----
unset ASCEND_LAUNCH_BLOCKING
export SGLANG_NPU_PROFILING=0 SGLANG_OPT_FUSE_MHC_POST_PRE=0
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_JIT_DEEPGEMM=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export HCCL_BUFFSIZE=1024 DEEPEP_HCCL_BUFFSIZE=1024
export TORCHDYNAMO_DISABLE=1 TASK_QUEUE_ENABLE=0 PYTHONUNBUFFERED=1

python3 - "$role" <<'PY'
from importlib import metadata, util
from pathlib import Path
import sys
root = Path.cwd()
import meteorjson
print("meteorjson", meteorjson.__file__)
for pkg in ("sglang", "sgl_kernel_npu", "memfabric_hybrid"):
    item = util.find_spec(pkg)
    if item is None:
        raise SystemExit("missing " + pkg)
    print(pkg, item.origin)
    if pkg == "sglang" and not Path(item.origin).is_relative_to(root/"sglang/python"):
        raise SystemExit("SGLang 路径不符")
    if pkg == "sgl_kernel_npu":
        path = Path(item.origin)
        target = root/"runs/mhc1210-efbbe19d" if sys.argv[1] == "prefill" else Path("/usr/local")
        if not path.is_relative_to(target):
            raise SystemExit("kernel 路径不符")
from sglang.srt.distributed.device_communicators.tent_transfer_engine import _import_tent
print("TENT", _import_tent().__file__)
if sys.argv[1] == "prefill":
    from cannbotdsl import from_tensor
    from attention.flash_kda.torch_extension import flash_kda, flash_kda_fwd, flash_kda_metadata
    print("FlashKDA", sys.modules["attention.flash_kda.torch_extension"].__file__)
    print("cannbot-dsl", metadata.version("cannbot-dsl"))
    if metadata.version("cannbot-dsl") != "0.8.5":
        raise SystemExit("请先核实 96 的 FlashKDA 依赖")
PY
export SGLANG_ADMIN_API_KEY="$(cat "$RUN/.admin-key")"
[[ -n "$SGLANG_ADMIN_API_KEY" ]]
args=(
    --model-path "$MODEL" --served-model-name GLM-5.3-Flash
    --quantization modelslim --load-format auto --trust-remote-code
    --device npu --attention-backend ascend
    --tp-size 8 --pp-size 1 --attn-dp-size "$attn_dp" --ep-size 8 --nnodes 1
    --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops
    --moe-ascend-ops-config "$moe_cfg"
    --disaggregation-mode "$role" --disaggregation-bootstrap-port 19003
    --disaggregation-transfer-backend mooncake
    --context-length 133120 --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk"
    --mem-fraction-static "$mem_frac" --page-size 64 --max-running-requests "$max_running"
    --kv-cache-dtype fp8_e4m3
    --speculative-draft-model-path "$MODEL" --speculative-draft-kv-cache-dtype bf16
    --speculative-algorithm NEXTN --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5
    --pre-warm-nccl --watchdog-timeout 1200 "${graph_args[@]}"
    --enable-metrics --enable-cache-report
    --host "$host" --port "$port"
    "${role_args[@]}"
)

echo "[ZS] base=0866c953bb code=6f351dc308 HCCL_OP_EXPANSION_MODE=$HCCL_OP_EXPANSION_MODE"
echo "[ZS] role=$role host=$host port=$port repo=$SGLANG_REPO"
echo "[ZS] moe_cfg=$moe_cfg max_run=$max_running mem_frac=$mem_frac"
exec python3 -m sglang.launch_server "${args[@]}"

```
# 开L3
```shell
#!/usr/bin/env bash
# 仅在 96/97 的现有专用容器内运行。每个角色占一个前台终端。
set +x
set -eo pipefail
umask 077
RUN=/home/t00906307
ROOT=$RUN/glm53-55315-zs-pd-9697
MODEL=/home/weight/GLM-5.3-Flash-w8a8-mxfp8
P_HOST=192.168.45.96; P_PORT=18824
D_HOST=192.168.45.97; D_PORT=18825
R_PORT=8001
SGLANG_REPO=$ROOT/sglang
FLASHKDA_PYTHON=$RUN/flashkda-python
[[ $# -ge 1 && $# -le 2 && "$(cd "$(dirname "$0")" && pwd -P)" == "$ROOT" ]] || { echo "请在 $ROOT 使用 prefill-check / prefill / decode / router"; exit 2; }
cd "$ROOT"
role=$1
# 无第二个参数就原样复现下午 T40。-78 只用于 0.68 容量不足后的配对重试。
trial=${2:-base}
p_mem=0.68
case "$trial" in
    base) p_run=40; d_run=160 ;;
    40-off|40-on|40-off-78|40-on-78) p_run=80; d_run=160 ;;
    48-off|48-on|48-off-78|48-on-78) p_run=96; d_run=192 ;;
    *) echo "未知对照组 $trial"; exit 2 ;;
esac
if [[ $trial == *-78 ]]; then p_mem=0.78; fi
mode=1
case "$role" in
    prefill-check) role=prefill; mode=check; host=$P_HOST; port=$P_PORT ;;
    prefill) host=$P_HOST; port=$P_PORT ;;
    decode) host=$D_HOST; port=$D_PORT ;;
    router) host=$P_HOST; port=$R_PORT ;;
    *) echo "用法 bash $0 {prefill-check|prefill|decode|router}"; exit 2 ;;
esac
[[ " $(hostname -I) " == *" $host "* ]] || { echo "请在 $host 的容器执行"; exit 2; }
mkdir -p runs
[[ ! -L runs ]]
exec 9>"runs/$role.lock"
flock -n 9 || { echo "$role 尚未退出"; exit 1; }
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,$P_HOST,$D_HOST" NO_PROXY="127.0.0.1,localhost,$P_HOST,$D_HOST"
unset SGLANG_ADMIN_API_KEY OPENAI_API_KEY API_KEY
python3 - "$host" "$port" "$role" <<'PY'
import socket, sys
for p in [int(sys.argv[2])] + ([19003] if sys.argv[3] == "prefill" else []):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((sys.argv[1], p))
PY
log=$ROOT/runs/$role.log
stamp=$(date +%Y%m%d-%H%M%S)-$$
[[ ! -L "$log" && ! -L "runs/$role.pid" ]]
if [[ -f "$log" ]]; then mv "$log" "$ROOT/runs/$role.$stamp.log"; fi
echo "$role PID $$，日志 $log，当前终端保持运行，Ctrl+C 停此角色"
echo $$ > "runs/$role.pid"
exec >>"$log" 2>&1
echo "[ZS] $role $$ $host:$port $stamp trial=$trial"
if [[ $role == router ]]; then
    [[ -x /usr/local/bin/sgl-router ]] || { echo '缺少 /usr/local/bin/sgl-router'; exit 1; }
    exec /usr/local/bin/sgl-router --model-id GLM-5.3-Flash --no-tokenizer \
        --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
        --host "$P_HOST" --port "$R_PORT" --chat-routing legacy --policy round_robin --request-timeout-secs 600
fi
[[ -r "$MODEL/config.json" && -s "$RUN/.admin-key" ]] || { echo "缺少 $MODEL/config.json 或 $RUN/.admin-key"; exit 1; }
# 只清本进程的实验变量。保留容器驱动、设备、网卡和 CANN 环境。
unset SGLANG_ASCEND_FLASH_KDA SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS SGLANG_NPU_GLM53_ZS
unset SGLANG_NPU_PD_POLL_SHM SGLANG_NPU_KPOOL_CP_SCRATCH SGLANG_NPU_KPOOL_FAST_PLAN
unset SGLANG_CP_INTERLEAVE_BLOCK_SIZE SGLANG_NPU_HYBRID_TAIL_TOKENS SGLANG_NPU_GLM53_KDA_MXFP8_MODULES
unset SGLANG_ENABLE_SPEC_V2 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW SGLANG_NPU_USE_MULTI_STREAM
unset SGLANG_DECODE_STATE_FREE_RADIX SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS
unset SGLANG_DISAGG_STAGING_BUFFER SGLANG_NPU_MEGA_MOE_FAST_PREP SGLANG_NPU_CP64_DSA_ONLY
unset MHC1210_TEST SGLANG_LOG_MAMBA_PREFIX_MATCH MOONCAKE_PROTOCOL MC_FORCE_TCP
unset SGLANG_IS_IN_CI ENABLE_PROFILING FLASH_KDA_ARCH SGLANG_OPT_GLM53_KDA_PTPC_MODULES PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
for vendor in customize custom_transformer; do
    v="$ASCEND_OPP_PATH/vendors/$vendor/bin/set_env.bash"
    [[ -r "$v" ]] && source "$v"
done
export HCCL_OP_EXPANSION_MODE=CCU_SCHED SGLANG_NPU_GLM53_ZS_REPORT=1
L3_EXTRA='{"master_server_address":"192.168.45.96:50051","master_metrics_port":9003,"metadata_server":"P2PHANDSHAKE","protocol":"tcp","global_segment_size":"16gb","local_hostname":"192.168.45.96","extra_backend_tag":"glm53-k40-L3","enable_ssd_offload":true,"ssd_offload_path":"/home/t00906307/mooncake_ssd_k40"}'
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
attn_dp=1

case "$role" in
    prefill)
        host=$P_HOST; port=$P_PORT
        chunk=40960; max_running=$p_run; mem_frac=$p_mem
        [[ -d "$FLASHKDA_PYTHON" ]] || { echo "缺少 $FLASHKDA_PYTHON"; exit 1; }
        echo "6f8e37c3897382404ef55962f14797a4bdcc6e5b056af62aac4d7232fc294677  balanced_r16.json" | sha256sum -c -
        python3 "$ROOT/build_mhc1210.py"
        export PYTHONPATH="$ROOT/runs/mhc1210-efbbe19d:$FLASHKDA_PYTHON:$PYTHONPATH"
        export SGLANG_CP_INTERLEAVE_BLOCK_SIZE=64 SGLANG_NPU_HYBRID_TAIL_TOKENS=13312
        export SGLANG_NPU_KPOOL_FAST_PLAN=1 SGLANG_NPU_GLM53_ZS=1 SGLANG_NPU_KPOOL_CP_SCRATCH="$mode"
        export SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS=1
        echo "[ZS 55315] scratch=$mode PR_CP64=1 FLASH_KDA=1 reuse_slots=1 tail=13312 fast_plan=1"
        export SGLANG_ASCEND_FLASH_KDA=1
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32)
        role_args=(--enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --mamba-track-interval 512
            --ep-num-redundant-experts 16 --init-expert-location "$ROOT/balanced_r16.json"
            --ep-dispatch-algorithm static --hybrid-cache-checkpoints-level 3 --max-mamba-cache-size "$((5 * p_run))"
            --enable-hierarchical-cache --hicache-io-backend kernel_ascend --hicache-mem-layout page_first
            --hicache-write-policy write_through --hicache-ratio 2 --hicache-storage-backend mooncake
            --hicache-storage-prefetch-policy wait_complete
            --hicache-storage-backend-extra-config "$L3_EXTRA")
        moe_cfg='{"prefill":"allgather","decode":"low_latency"}'
        if [[ $trial == *-on || $trial == *-on-78 ]]; then
            moe_cfg='{"prefill":"fused_op","decode":"low_latency","fused_op_max_tokens_per_rank":5120}'
        fi
        ;;
    decode)
        host=$D_HOST; port=$D_PORT
        chunk=16384; max_running=$d_run; mem_frac=0.82
        attn_dp=4
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32 40 48 56 64 80 96 112 128)
        export HCCL_IF_BASE_PORT=61010 HCCL_NPU_SOCKET_PORT_RANGE=61010-61020
        export SGLANG_DECODE_STATE_FREE_RADIX=1
        export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
        export SGLANG_ENABLE_SPEC_V2=1 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1 SGLANG_NPU_USE_MULTI_STREAM=1
        role_args=(--disaggregation-decode-enable-radix-cache --max-mamba-cache-size "$d_run")
        moe_cfg='{"prefill":"allgather","decode":"low_latency"}'
        if [[ $trial == *-on || $trial == *-on-78 ]]; then
            moe_cfg='{"prefill":"allgather","decode":"fused_op","fused_op_max_tokens_per_rank":1120}'
        fi
        ;;
esac
export SGLANG_HOST_IP="$host"

# ---- KV 传输：mooncake + memfabric ----
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent MF_PROTOCOL=device_urma
export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'
mf_dir=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))' 2>/dev/null || true)
[[ -n ${mf_dir} && -r "$mf_dir/libmf_smem.so" ]] && export LD_LIBRARY_PATH="$mf_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---- 运行时开关 ----
unset ASCEND_LAUNCH_BLOCKING
export SGLANG_NPU_PROFILING=0 SGLANG_OPT_FUSE_MHC_POST_PRE=0
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_JIT_DEEPGEMM=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export HCCL_BUFFSIZE=1024 DEEPEP_HCCL_BUFFSIZE=1024
export TORCHDYNAMO_DISABLE=1 TASK_QUEUE_ENABLE=0 PYTHONUNBUFFERED=1

python3 - "$role" <<'PY'
from importlib import metadata, util
from pathlib import Path
import sys
root = Path.cwd()
import meteorjson
print("meteorjson", meteorjson.__file__)
for pkg in ("sglang", "sgl_kernel_npu", "memfabric_hybrid"):
    item = util.find_spec(pkg)
    if item is None:
        raise SystemExit("missing " + pkg)
    print(pkg, item.origin)
    if pkg == "sglang" and not Path(item.origin).is_relative_to(root/"sglang/python"):
        raise SystemExit("SGLang 路径不符")
    if pkg == "sgl_kernel_npu":
        path = Path(item.origin)
        target = root/"runs/mhc1210-efbbe19d" if sys.argv[1] == "prefill" else Path("/usr/local")
        if not path.is_relative_to(target):
            raise SystemExit("kernel 路径不符")
from sglang.srt.distributed.device_communicators.tent_transfer_engine import _import_tent
print("TENT", _import_tent().__file__)
if sys.argv[1] == "prefill":
    from cannbotdsl import from_tensor
    from attention.flash_kda.torch_extension import flash_kda, flash_kda_fwd, flash_kda_metadata
    print("FlashKDA", sys.modules["attention.flash_kda.torch_extension"].__file__)
    print("cannbot-dsl", metadata.version("cannbot-dsl"))
    if metadata.version("cannbot-dsl") != "0.8.5":
        raise SystemExit("请先核实 96 的 FlashKDA 依赖")
PY
export SGLANG_ADMIN_API_KEY="$(cat "$RUN/.admin-key")"
[[ -n "$SGLANG_ADMIN_API_KEY" ]]
args=(
    --model-path "$MODEL" --served-model-name GLM-5.3-Flash
    --quantization modelslim --load-format auto --trust-remote-code
    --device npu --attention-backend ascend
    --tp-size 8 --pp-size 1 --attn-dp-size "$attn_dp" --ep-size 8 --nnodes 1
    --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops
    --moe-ascend-ops-config "$moe_cfg"
    --disaggregation-mode "$role" --disaggregation-bootstrap-port 19003
    --disaggregation-transfer-backend mooncake
    --context-length 133120 --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk"
    --mem-fraction-static "$mem_frac" --page-size 64 --max-running-requests "$max_running"
    --kv-cache-dtype fp8_e4m3
    --speculative-draft-model-path "$MODEL" --speculative-draft-kv-cache-dtype fp8_e4m3
    --speculative-algorithm NEXTN --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5
    --pre-warm-nccl --watchdog-timeout 1200 "${graph_args[@]}"
    --enable-metrics --enable-cache-report
    --host "$host" --port "$port"
    "${role_args[@]}"
)

echo "[ZS] base=0866c953bb code=6f351dc308 HCCL_OP_EXPANSION_MODE=$HCCL_OP_EXPANSION_MODE"
echo "[ZS] role=$role host=$host port=$port repo=$SGLANG_REPO"
echo "[ZS] moe_cfg=$moe_cfg max_run=$max_running mem_frac=$mem_frac"
exec python3 -m sglang.launch_server "${args[@]}"
```