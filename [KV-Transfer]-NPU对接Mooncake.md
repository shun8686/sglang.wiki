## 1. 背景

PD 分离（Prefill/Decode disaggregation）下，Prefill 实例算完首 token 后要把 KV Cache 跨机/跨卡搬到 Decode 实例。这条"KV Transfer"链路分为：

- **控制面**：实例间 bootstrap、元数据交换（buffer 指针、KV indices、目标 slot）、状态机推进（`KVPoll`：Bootstrapping → WaitingForInput → Transferring → Success/Failed）。
- **数据面**：实际的 KV 页拷贝。CUDA 上通常走 RDMA（Mooncake Transfer Engine）；NPU 上底层能力是昇腾的 SDMA / device RDMA，由华为 MemFabric 库（`libmf_smem.so`，`smem_trans_*` API）提供。

sglang 先后存在两代 NPU 适配方案：

- **老方案**：在 sglang 内新增 `--disaggregation-transfer-backend ascend`，Python 层直接封装 memfabric 的 Python 绑定。
- **新方案**：sglang 业务代码零改动，复用 `--disaggregation-transfer-backend mooncake`；NPU 适配下沉到 Mooncake 分支新增的 TENT `MemFabricTransport`，由它 dlopen `libmf_smem.so` 完成传输。

---

## 2. 老方案：sglang 内置 Ascend 后端

### 2.1 设计思路

不新造 PD 协议，而是**复用 Mooncake 的整套控制面，只替换数据面**。`AscendKVSender / AscendKVReceiver / AscendKVBootstrapServer` 均为空子类，真正重写的只有 Manager 与 Engine。

### 2.2 分层与继承

| 层 | 位置 | 内容 |
|---|---|---|
| 抽象层 | `python/sglang/srt/disaggregation/base/conn.py` | `KVArgs`、`KVPoll`、`StateType`，Manager/Sender/Receiver/BootstrapServer 接口 |
| 控制面 | `disaggregation/common/conn.py` | `CommonKVManager/Sender/Receiver/BootstrapServer`：bootstrap HTTP+ZMQ、peer 注册、transfer worker 线程池、失败/abort 处理、状态机 |
| Mooncake 绑定 | `disaggregation/mooncake/conn.py` | `MooncakeKVManager(StagingManagerMixin, CommonKVManager)`，提供 `send_kvcache / _transfer_data / send_aux` 等具体实现 |
| Ascend 适配 | `disaggregation/ascend/conn.py` | `AscendKVManager(MooncakeKVManager)`（~500 行），覆盖引擎初始化、buffer 注册、KV 层切片、DCP 重排 |
| 数据面 | `disaggregation/ascend/transfer_engine.py` | `AscendTransferEngine(MooncakeTransferEngine)`，内部持有 `memfabric_hybrid.TransferEngine`（memfabric 仓的 Python 绑定） |

后端注册点在 `disaggregation/utils.py`（`TransferBackend.ASCEND` 分支，`get_kv_class`），默认后端仍是 `mooncake`，需显式 `--disaggregation-transfer-backend ascend`。Prefill 侧创建 Manager 时额外传入 NPU 独有的 `dcp_remote_decode_layout`（`disaggregation/prefill.py`）。

### 2.3 端到端数据流

1. **建链**：两侧各自创建 MemFabric 引擎并注册 KV/aux/state 内存；Prefill 向 Bootstrap 服务注册自身信息。
2. **握手**：Decode 的 Receiver 从 Bootstrap 拿到 Prefill 地址，反向注册自己的 `KVArgs`（buffer 指针、item_len、session_id、layer id、DCP 信息），再经 ZMQ 发送 `send_metadata(kv_indices, aux_index, state_indices, decode_prefix_len)`。
3. **传输**：Prefill 的 `AscendKVSender.send()` 只入队；`transfer_worker` 线程逐 peer 执行 `send_kvcache`，把 `(src_addr, dst_addr, len)` 三元组拼成 block 列表，一次 `_transfer_data` → `engine.batch_transfer_sync` → `batch_transfer_sync_write`，**单边写**（Prefill 直接写 Decode 已注册地址）。
4. **收尾**：首 token/logprobs/sampling mask 等 aux 数据走同一引擎 `send_aux`；双方经 `KVPoll` 与 Bootstrap 消息推进状态。

### 2.4 NPU 专属适配点

- **传输引擎与寻址**：`ASCEND_MF_STORE_URL` 指定集中式 store 做 rendezvous（P/D 必须同值）；`session_id = 本机 IP + engine.get_rpc_port()`。协议默认 `sdma`，`ASCEND_MF_TRANSFER_PROTOCOL` 可切 `device_rdma / device_urma`；`device_rdma` 会先在 world group 上做一次 `all_gather` 预热 HCCL，避免与 RDMA 初始化冲突。
- **注册策略**：KV、aux、所有 state 组件合成一次 `batch_register`，利用 MemFabric 的 2 MiB 对齐合并重叠区间。
- **KV 内存布局与 PP 切片**：NPU MLA pool 按 buffer 类型分组（`[各层 K][各层 V(rope)][index K][index scale]`，`hardware_backend/npu/memory_pool_npu.py`），`kv_buf_groups = 3`（含 indexer）或 2。`get_mla_kv_ptrs_with_pp` 按组以 `hidden_kv_layers` 偏移切 PP 层区间；draft KV 仅追加在最后一个 PP rank；hybrid MLA + PP>1 时走 `_send_kvcache_generic` 按 global layer id 配对。
- **DCP 重排**：仅支持 prefill DCP=1 → decode DCP=N。"页交织"实现：prefill 物理页映射到 decode virtual page 槽位，整页直传，禁用 DCP pack buffer；index/index-scale 走 global slots，`item_len` 乘 `dcp_size`，并做几何一致性校验（`send_kvcache_dcp`）。
- **DeepSeek-V4 状态组件**：C128 压缩 KV 作为独立 state component（`AscendStateType.DSV4_C128`）；A5（CYCLE cache_mode）上 C4 压缩状态从 SWA 拆出单独注册（`DSV4_C4_STATE`），因两侧 ring 大小可能不同，按逻辑位置各自映射本地 ring（`hardware_backend/npu/dsv4/dsv4_memory_pool.py`）。
- **aux 与元数据在 device 上**：Ascend 的 `MetadataBuffers` 分配在 NPU 而非 CPU，元数据经 D2D 通道搬运；`bootstrap_room` 用 int64（NPU 无 uint64）。
- **已知限制**：HiSparse 目标侧 device KV indices 直接 `NotImplementedError`；DCP 仅单向扩缩。

### 2.5 老方案小结

优点是落地早、与 sglang PD 控制面深度耦合、能表达 NPU 特有布局；代价是 sglang 侧维护了 ~500 行 ascend 专属传输代码 + 引擎封装 + pool/arg_groups 适配，且 rendezvous 依赖外部集中 store。

---

## 3. 新方案：Mooncake（TENT）+ MemFabric

### 3.1 设计思路

适配层整体下沉：sglang 使用原生 Mooncake 后端（业务零改动），NPU 差异收敛进 Mooncake 分支 `br_fix_mf_npu_sdma` 新增的 TENT `MemFabricTransport`；MemFabricTransport 通过 dlopen 加载 `memfabric_hybrid` 仓构建的 `libmf_smem.so`，以 `smem_trans_*` C API 完成 SDMA/RDMA 批量传输。

### 3.2 三层架构

**（1）sglang 侧：复用标准 mooncake 后端，仅两个环境变量开关**

- `--disaggregation-transfer-backend mooncake` → 原生 `MooncakeKVManager / MooncakeKVSender / MooncakeKVReceiver`，bootstrap、握手、transfer worker、状态机完全不变。
- 唯一 NPU 钩子（已合入 sglang）：`python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py` 中，`ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1` 时 segment 名变为 `ip:port:npu_X`（`ASCEND_NPU_PHY_ID` 指定物理卡号，默认用 `gpu_id`），protocol 固定为 `"ascend"`。env 定义见 `python/sglang/srt/environ.py`（`ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE`、`ASCEND_NPU_PHY_ID`）。
- 数据面调用链：`batch_transfer_sync` → `engine.batch_transfer_sync_write`（mooncake python 绑定）→ C++ `TransferEngine`；sglang 不感知底层是 RDMA 还是 NPU SDMA。
- NPU 的 KV 分组布局（MLA `[K][V][index]`）由共享的 `get_kv_buf_infos` / `kv_buf_groups` 表达，Mooncake 通用路径可直接消费。

**（2）Mooncake 分支：TENT 运行时 + 新增 MemFabricTransport**

Mooncake 仓内双引擎并存：legacy `MultiTransport`（`protocol=ascend` → `AscendDirectTransport`，走 ADXL/HIXL，segment 名 `ip:port:npu_X` 由 `common.h` 的 `parseHostNameWithPortAscend` 解析）；新方案设 `MC_USE_TENT=1` 切到 **TENT 运行时**，`MC_TENT_CONF` 指向的 JSON 中 `transports/memfabric/enable: true` 时由 `tent/src/runtime/transport_loader.cpp` 加载 MemFabric transport。

核心新代码：`mooncake-transfer-engine/tent/src/transport/memfabric/`

- `memfabric_under_api.h/cpp`：`dlopen("libmf_smem.so")` 并 dlsym 出 13 个函数指针（`smem_trans_init / config_init / create / destroy / get_rpc_port / register_mem / batch_register_mem / deregister_mem / batch_copy / batch_status_query / set_log_level` 等）。**编译期零依赖** memfabric 头文件，运行期从 `LD_LIBRARY_PATH` 加载；库句柄用引用计数（`g_init_ref_`）管理。
- `memfabric_transport.cpp`：实现 TENT `Transport` 接口（`install / submitTransferTasks / getTransferStatus / addMemoryBuffer / quiesce`）：
  - **延迟初始化**：`install()` 只解析配置（`MF_PROTOCOL` → `device_sdma / device_rdma / host_rdma / device_urma / device_uboe`）；真正的 `smem_trans_init / create` 推迟到首次注册内存时执行——因为注册线程已经 `aclrtSetDevice` 绑好卡（顶提交 "Defer device initialization"）。创建后用 `smem_trans_get_rpc_port` 取实际端口。
  - **注册**：所有 buffer 按 **2 MiB 对齐**（`kRegistrationAlignment`）向上/向下取整，合并重叠区间后 `smem_trans_batch_register_mem`；已注册区间记录进 `registered_ranges_` 且**不随 remove 真正反注册**（"reuse aligned registrations"，修复 KV/aux buffer 交叠时重复注册被 SMEM 拒绝的问题）。纯本地 SDMA 读写（`SMEMB_DATA_OP_SDMA` + `kLocalReadWrite`）只打 transport 标记、不注册。
  - **传输**：`submitTransferTasks` 先校验范围、按 `(dest_url, read/write)` 分组，再按两端 2 MiB 注册边界把每个逻辑 buffer 切成若干原生 slice，一次 `smem_trans_batch_copy` 异步提交（`SMEM_TRANS_OP_WRITE/READ`）。
  - **完成语义**：`getTransferStatus` 轮询 `smem_trans_batch_status_query`；`SM_NEED_RETRY`=pending，`SM_OK` 表示该 batch 的内存访问已全部停止（即便 result 报失败）。查询结果一次性消费，adapter 内部缓存终态并广播给同一 vendor batch 的所有任务。
  - **quiesce**：停止新提交并轮询在途任务直到完成或 `MF_TRANSFER_TIMEOUT`（默认 10000 ms）超时；超时只报错、不取消后端操作，也不是 buffer 可安全回收的证明。
- **寻址 / rendezvous**：对端 `ip:smem_port` 写入 segment 元数据 `device_attrs["memfabric_unique_id"]`，经 Mooncake metastore（sglang 场景为 `P2PHANDSHAKE`）同步；`resolveDestUrl` 按 `target_id` 查 segment 缓存取回。**取代了老方案的 `ASCEND_MF_STORE_URL` 集中 store**。
- **传输选择**：MemFabric 作为 TENT 的一种 transport 参与 selector 与 failover，声明 `dram_to_dram / dram_to_gpu / gpu_to_dram / gpu_to_gpu` 全部能力，由 buffer 位置探测决定命中。
- 配套：`tent/include/tent/transport/memfabric/memfabric_types.h` 定义 SMEM ABI（`smem_trans_config_t`、`smem_trans_batch_params_t` 等）；Store 场景还有 `memfabric_allocator.h`（`agent_mode / store_te_init / fabric_mem`，KV Transfer 不依赖）；单测 `tent/tests/memfabric_transport_test.cpp` 支持 mock ACL（`mock_acl/acl_stub.cpp`），无真卡可跑。设计文档：`docs/source/design/transfer-engine/transport/memfabric_transport.md`。

**（3）memfabric_hybrid 仓：`libmf_smem.so` 的提供方**

- `src/smem/csrc/smem_trans/`：`smem_trans_*` API 实现（连接管理 `smem_trans_connection.cpp`、批量拷贝入口 `smem_trans_entry.cpp`）。
- `src/smem/csrc/config_store/`：smem 实例间的 rendezvous，backend 可插拔（`tcp_store` / `etcd` / `local_memory`）——这是 smem 自己的对等发现，与 Mooncake metastore 是两套；Mooncake 只把 `ip:port` 字符串透传给 smem。
- `src/smem/csrc/smem_bm/`、`smem_shm/`：大消息与主机共享内存通道；`src/hybm/`：混合内存管理。
- 同一 wheel（`python/memfabric_hybrid/setup.py`）还打包了老方案使用的 Python 绑定 `memfabric_hybrid.TransferEngine`（`src/smem/csrc/python_wrapper/memfabric_hybrid/pymf_hybrid.cpp`）。**新方案不经过该 Python 绑定**，Mooncake 直接 dlopen wheel 内的 `site-packages/memfabric_hybrid/lib/libmf_smem.so`。

### 3.3 一次 KV 传输的完整链路（新方案）

1. **启动**：sglang 每 rank 创建 `MooncakeTransferEngine`，`TransferEngine().initialize("ip:port:npu_X", "P2PHANDSHAKE", "ascend", "")`；TENT 启动 RPC，segment 名携带 NPU 卡号。
2. **注册**：`MooncakeKVManager` 把 KV/aux buffer 指针交给引擎 → TENT `addMemoryBuffer` → `MemFabricTransport` 首次注册时完成 `aclrtGetDevice` → `smem_trans_init(deviceId)` → `smem_trans_create(role=SMEM_TRANS_BOTH, url=ip:0)` → 取得实际端口并把 `memfabric_unique_id` 发布到 metastore。
3. **握手/调度**：完全沿用 sglang mooncake 后端（bootstrap 注册、ZMQ 元数据、`KVPoll` 状态机）。
4. **传输**：sender `batch_transfer_sync_write(session_id, srcs, dsts, lens)` → TENT 按目标 segment 查 `memfabric_unique_id` 得 `destUrl` → 分组切片 → `smem_trans_batch_copy(WRITE)` → 轮询 `smem_trans_batch_status_query` 至完成。底层通道由 `MF_PROTOCOL` 决定（默认 SDMA，可切 device RDMA）。

### 3.4 部署形态

```bash
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1    # sglang：protocol=ascend + segment 名带 npu_X
export MC_USE_TENT=1                             # Mooncake 切 TENT 运行时
export MC_TENT_CONF=/path/to/memfabric_tent.json # {"transports":{"memfabric":{"enable":true}}}
export MF_PROTOCOL=device_sdma                   # 或 device_rdma / host_rdma / device_urma / device_uboe
SITE_PKG=$(python3 -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SITE_PKG/memfabric_hybrid/lib:$LD_LIBRARY_PATH

sglang serve ... --disaggregation-transfer-backend mooncake
```

构建：Mooncake 需 `-DUSE_TENT=ON -DUSE_MEMFABRIC=ON`（`USE_MEMFABRIC` 自动带 ACL 头/库路径，与 `USE_ASCEND / USE_ASCEND_DIRECT` 解耦）；memfabric 侧 `pip install` 对应 wheel 即可，无需向 Mooncake 提供头文件。

---

## 4. 新老方案对照

| 维度 | 老方案（sglang ascend 后端） | 新方案（Mooncake + MemFabric） |
|---|---|---|
| 后端开关 | `--disaggregation-transfer-backend ascend` | `--disaggregation-transfer-backend mooncake` + `ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1` |
| sglang 改动 | `ascend/conn.py`（~500 行）+ 引擎封装 + pool / arg_groups 适配 | 仅 2 个 env（已合入），业务零改动 |
| 控制面 | 继承 common/mooncake conn，sglang Python 管理 | 原生 mooncake conn，完全不感知 NPU |
| Python 绑定 | `memfabric_hybrid.TransferEngine` | 不使用；C++ 层 dlopen `libmf_smem.so` |
| 引擎生命周期 | sglang Python 进程内管理 | Mooncake TENT 管理（含 quiesce / 超时 / 指标 / failover） |
| Rendezvous | `ASCEND_MF_STORE_URL` 集中式 store | Mooncake metastore 中的 `memfabric_unique_id`（P2PHANDSHAKE 同步） |
| 协议选择 | `ASCEND_MF_TRANSFER_PROTOCOL=sdma/...` | `MF_PROTOCOL=device_sdma/device_rdma/...` |
| 内存注册 | Python 侧单批注册、2 MiB 对齐 | C++ 侧 2 MiB 对齐 + 重叠合并 + `registered_ranges_` 永久保留（修 overlapping registrations） |
| DCP / PP / 布局适配 | sglang 侧 `send_kvcache_dcp`、按 buffer 组切层等专属逻辑 | 回归 Mooncake 通用路径（`get_kv_buf_infos` / `kv_buf_groups`） |
| 设备绑定时机 | Python 侧初始化时 | 延迟到首次注册内存的线程（`aclrtGetDevice`） |
| 可测性 | 依赖真卡 | `tent_memfabric_transport_test` 支持 mock ACL，无卡可跑 |

## 5. 迁移注意点

- **线程前提**：新方案把 device 绑定推迟到"首次注册内存的线程"。sglang 的 worker 线程模型天然满足；若未来注册路径换线程，需要确保该线程已 `aclrtSetDevice`。
- **quiesce 语义**：超时不会取消后端操作，也不是 buffer 可回收的证明；异常退出路径要给 buffer 回收留余量。
- **状态查询一次性消费**：adapter 内部做终态缓存，同一 vendor batch 的多任务轮询不会重复消费；排查传输挂起先看 `batch_status_cache` 相关日志。
- **协议二选一**：构建时默认 `Ascend Direct（HIXL）` 与 `MemFabric` 只启用其一；TENT 下混部依赖 `MC_TENT_CONF` 的显式 enable。
- **分支状态**：当前 HEAD 为修复向提交（NPU setup + overlapping registrations），主线功能已就绪、处于打磨阶段。上生产前建议先跑 `tent_memfabric_transport_test` 与 `transfer_engine_ascend_one_sided` 示例验证。

## 6. 读代码路径

- **老方案**：`disaggregation/base/conn.py`（接口/状态机）→ `disaggregation/common/conn.py`（Sender/Receiver/Bootstrap）→ `disaggregation/mooncake/conn.py`（transfer_worker 主干）→ `disaggregation/ascend/conn.py`（全部 NPU 差异）→ `disaggregation/ascend/transfer_engine.py`。部署环境变量见 `docs/docs/advanced_features/pd_disaggregation.mdx`。
- **新方案**：sglang 侧 `distributed/device_communicators/mooncake_transfer_engine.py`（ascend 开关）→ Mooncake 分支 `mooncake-integration/transfer_engine/transfer_engine_py.cpp`（python 绑定）→ `mooncake-transfer-engine/src/transfer_engine.cpp`（`MC_USE_TENT` 分流）→ `tent/src/runtime/transport_loader.cpp`（memfabric enable）→ `tent/src/transport/memfabric/memfabric_transport.cpp` + `memfabric_under_api.cpp` → memfabric 仓 `src/smem/csrc/smem_trans/`。设计文档：`docs/source/design/transfer-engine/transport/memfabric_transport.md`。


# 测试脚本

env.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

export PYTHON_BIN=/usr/local/python3.12.13/bin/python3

export MODEL_PATH=/mnt/share/weight/DeepSeek-V4-Flash
export SERVED_MODEL_NAME=v4

# SGLang 源码
export PYTHONPATH="/mnt/share/c00985000/code-moon/sglang/python${PYTHONPATH:+:$PYTHONPATH}"

# 本机业务 IP
export PD_HOST_IP=172.27.27.113
export MOONCAKE_LOCAL_HOSTNAME="$PD_HOST_IP"

# Mooncake + TENT + MemFabric
export MC_USE_TENT=1
export MC_STORE_MEMCPY=0
export MF_PROTOCOL=device_urma

export MOONCAKE_PROTOCOL=ascend
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export MF_TRANSFER_TIMEOUT=10000

# A5 / Ascend 950DT
export ASCEND_USE_FIA=1

# export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
# export ASCEND_MF_STORE_URL="tcp://127.0.0.1:24667"
# export MF_CONFIG_STORE_URL="tcp://127.0.0.1:24667"
# export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export ASCEND_USE_FIA=1
export SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM=1


export IS_DEEPSEEK_V4=1

# Ascend DSV4 算子路径
export USE_FUSED_HC_PRE_ASCENDC=1
export SGLANG_DSV4_NPU_FUSED_COMPRESSOR=1

# 避免走 CUDA JIT Hash TopK（已由本地源码确认）
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False

# 禁用参考脚本未使用的 TileLang mHC 路径
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False

# 其余参考脚本中的计算兼容性配置
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# NPU Runtime
export STREAMS_PER_DEVICE=32
export TASK_QUEUE_ENABLE=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
# Ascend 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh

# 仅用于定位 NPU 算子异常
# export ASCEND_LAUNCH_BLOCKING=1

export SGLANG_TORCH_PROFILER_DIR="./sglang_profile1/"
export SGLANG_PROFILE_WITH_STACK=False
# TENT 配置
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MC_TENT_CONF="$SCRIPT_DIR/memfabric_tent.json"

#
# 加载两个自定义算子包
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
# 清理可能干扰本次验证的旧配置
unset MC_FORCE_TCP
unset MF_DATA_OP_TYPE
unset SGLANG_MF_SPLIT_PROTOCOLS
unset SGLANG_HICACHE_MOONCAKE_MEMFABRIC_PROTOCOL
unset MC_MEMFABRIC_SDMA_OFFLOAD_POOL
unset MC_MEMFABRIC_SDMA_POOL_BYTES
unset SGLANG_MF_AUDIT_ONLY
unset SGLANG_HICACHE_MOONCAKE_CONFIG_PATH
unset SGLANG_HICACHE_MOONCAKE_REUSE_TE
```

prefill.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

exec "$PYTHON_BIN" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --tp 4 \
  --dp 4 \
  --enable-dp-attention \
  --host 0.0.0.0 \
  --port 30200 \
  --trust-remote-code \
  --schedule-policy fcfs \
  --chunked-prefill-size -1 \
  --schedule-conservativeness 0.3 \
  --disable-overlap-schedule \
  --mem-fraction-static 0.8 \
  --context-length 4096 \
  --max-running-requests 8 \
  --enable-metrics \
  --enable-metrics-for-all-schedulers \
  --disaggregation-bootstrap-port 31200
```

decode.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7

exec "$PYTHON_BIN" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --tp 4 \
  --dp 4 \
  --enable-dp-attention \
  --host 0.0.0.0 \
  --port 30210 \
  --trust-remote-code \
  --schedule-policy fcfs \
  --mem-fraction-static 0.8 \
  --context-length 4096 \
  --max-running-requests 8 \
  --enable-metrics \
  --enable-metrics-for-all-schedulers \
  --disaggregation-bootstrap-port 31200
```

router.sh
```shell
#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

exec "$PYTHON_BIN" -m sglang_router.launch_router \
  --pd-disaggregation \
  --policy cache_aware \
  --prefill http://127.0.0.1:30200 31200 \
  --decode http://127.0.0.1:30210 \
  --host 0.0.0.0 \
  --port 8120
```

memfabric_tent.json
```json
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "172.27.7.113",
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

```

# 其他
## 编译
拉代码
```
git clone https://github.com/kvcache-ai/Mooncake.git
git clone https://gitcode.com/Ascend/memfabric_hybrid.git
```
安装编译依赖
```shell
apt-get update

apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    curl \
    ca-certificates \
    pkg-config \
    patchelf \
    libyaml-cpp-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libjsoncpp-dev \
    libunwind-dev \
    libnuma-dev \
    libasio-dev \
    libboost-dev \
    libssl-dev \
    libcurl4-openssl-dev \
    libgrpc++-dev \
    libprotobuf-dev \
    protobuf-compiler-grpc \
    liburing-dev \
    libmsgpack-dev \
    libzstd-dev \
    libxxhash-dev \
    libcli11-dev \
    libibverbs-dev
```
安装很慢的话可以换华为源
```
cp /etc/apt/sources.list /etc/apt/sources.list.bak

sed -i \
  's|http://ports.ubuntu.com/ubuntu-ports/|http://repo.huaweicloud.com/ubuntu-ports/|g' \
  /etc/apt/sources.list
apt-get update
```
编译脚本build_mooncake.sh，注意MOONCAKE_DIR和MEMFABRIC_DIR是刚拉的代码，BUILD_MEMFABRIC默认为0表示不编译安装mf，为1编译安装
```
#!/usr/bin/env bash
set -eo pipefail

#只生成 whl；BUILD_MEMFABRIC=1 时先编译 MemFabric。
PYTHON_BIN="${PYTHON_BIN:-python3}"
MOONCAKE_DIR="${MOONCAKE_DIR:-/mnt/share/c00985000/code/Mooncake}"
MOONCAKE_DIR="$(cd -- "$MOONCAKE_DIR" && pwd)"
MEMFABRIC_DIR="${MEMFABRIC_DIR:-/mnt/share/c00985000/code/memfabric_hybrid}"
BUILD_MEMFABRIC="${BUILD_MEMFABRIC:-0}"
BUILD_DIR="${BUILD_DIR:-$MOONCAKE_DIR/build/memfabric-wheel}"
WHEEL_DIR="${WHEEL_DIR:-$MOONCAKE_DIR/dist}"
export CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS:-16}"

PYTHON_BIN="$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"

# --no-build-isolation 要求构建依赖安装在同一个 Python 环境中。
case "${INSTALL_DEPS:-1}" in
  1)
    "$PYTHON_BIN" -m pip install \
      'scikit-build-core>=1.0' 'pybind11>=2.13' 'numpy>=1.24' \
      'setuptools>=61' 'pip>=23' wheel
    ;;
  0) ;;
  *) echo "INSTALL_DEPS must be 0 or 1" >&2; exit 2 ;;
esac
if ! "$PYTHON_BIN" -c 'import scikit_build_core.build, pybind11, numpy'; then
  echo "Python build dependencies are unavailable in $PYTHON_BIN." >&2
  echo "Run this script with INSTALL_DEPS=1 to install them." >&2
  exit 1
fi


mkdir -p "$BUILD_DIR" "$WHEEL_DIR"
BUILD_DIR="$(cd -- "$BUILD_DIR" && pwd)"
WHEEL_DIR="$(cd -- "$WHEEL_DIR" && pwd)"

if [[ "$BUILD_MEMFABRIC" == 1 ]]; then
  if [[ ! -f "$MEMFABRIC_DIR/script/build_and_pack_run.sh" ]]; then
    echo "MemFabric build script not found: $MEMFABRIC_DIR/script/build_and_pack_run.sh" >&2
    exit 1
  fi
  (
    # MemFabric 使用 python3 和 PYTHON_HOME，统一到 Mooncake 选择的 Python。
    unset multiple_python
    export PYTHON_HOME="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
    export PATH="$PYTHON_HOME/bin:$PATH"
    export MF_BUILD_JOBS="${BUILD_JOBS:-16}"
    bash "$MEMFABRIC_DIR/script/build_and_pack_run.sh" \
      --build_mode RELEASE --build_open_abi OFF --build_python ON --xpu_type NPU \
      --build_hcom OFF --build_hcom_rdma ON --build_etcd_backend OFF
  )
  cp "$MEMFABRIC_DIR"/output/memfabric_hybrid/wheel/memfabric_hybrid-*.whl "$WHEEL_DIR/"
  "$PYTHON_BIN" -m pip install --no-deps --force-reinstall "$MEMFABRIC_DIR"/output/memfabric_hybrid/wheel/memfabric_hybrid-*.whl
elif [[ "$BUILD_MEMFABRIC" != 0 ]]; then
  echo "BUILD_MEMFABRIC must be 0 or 1" >&2
  exit 2
fi

# 当前适配在运行时 dlopen MemFabric，编译 Mooncake 不需要其头文件或预先安装的包。
export CMAKE_PREFIX_PATH="$("$PYTHON_BIN" -m pybind11 --cmakedir)${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

# 优先复用现有 YLT，缺失时下载 Mooncake 当前基线使用的依赖版本。
YLT_VERSION=7801bc9ad9021781f15217552214e325a1cf7373
YLT_SOURCE_DIR="${YLT_SOURCE_DIR:-$MOONCAKE_DIR/extern/yalantinglibs}"
if [[ ! -f "$YLT_SOURCE_DIR/CMakeLists.txt" ]]; then
  YLT_SOURCE_DIR="$BUILD_DIR/thirdparty/yalantinglibs-$YLT_VERSION"
  if [[ ! -f "$YLT_SOURCE_DIR/CMakeLists.txt" ]]; then
    mkdir -p "$YLT_SOURCE_DIR"
    curl -k --fail --location --retry 3 \
      "https://codeload.github.com/alibaba/yalantinglibs/tar.gz/$YLT_VERSION" \
      | tar xz --strip-components=1 -C "$YLT_SOURCE_DIR"
  fi
fi

YLT_SOURCE_DIR="$(cd -- "$YLT_SOURCE_DIR" && pwd)"
cd "$MOONCAKE_DIR"
"$PYTHON_BIN" -m pip wheel . --no-deps --no-build-isolation --verbose \
  --wheel-dir "$WHEEL_DIR" -Cbuild-dir="$BUILD_DIR" \
  -Ccmake.define.FETCHCONTENT_SOURCE_DIR_YALANTINGLIBS="$YLT_SOURCE_DIR" \
  -Ccmake.define.WITH_STORE=ON -Ccmake.define.USE_TENT=ON -Ccmake.define.USE_MEMFABRIC=ON \
  -Ccmake.define.USE_CUDA=OFF -Ccmake.define.USE_ASCEND=OFF -Ccmake.define.USE_ASCEND_DIRECT=OFF \
  -Ccmake.define.WITH_STORE_RUST=OFF -Ccmake.define.WITH_STORE_RS=OFF -Ccmake.define.WITH_STORE_GO=OFF \
  -Ccmake.define.BUILD_SHARED_LIBS=ON -Ccmake.define.BUILD_UNIT_TESTS=OFF \
  -Ccmake.define.BUILD_EXAMPLES=OFF -Ccmake.define.BUILD_BENCHMARK=OFF \
  -Ccmake.define.ENABLE_DEBUG_SYMBOLS=OFF

printf '\nWheel 输出目录：%s\n' "$WHEEL_DIR"
ls -lh "$WHEEL_DIR"/*.whl
```
```
bash build_mooncake.sh
```
安装mooncake whl，路径在Mooncake/dist下面
```
pip install /mnt/share/c00985000/code/Mooncake/dist/mooncake_transfer_engine-0.3.12.post1-cp312-cp312-linux_aarch64.whl --force --no-deps
```