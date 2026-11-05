# 测试脚本修改

1、去掉老方案的MF环境变量ASCEND_MF_STORE_URL  

2、创建配置文件memfabric_tent.json  
默认只需将rpc_server_hostname取值替换为本机IP  
```json
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "61.47.19.70",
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
字段 | 说明
-- | --
metadata_type | p2p 表示点对点元数据交换，无需独立 metadata server
rpc_server_hostname | Tent RPC 绑定的本机主机名或 IP
rpc_server_port | 0 表示随机端口
transports.memfabric.enable | 启用 MemFabric，其余传输应显式设为 false
policy[].transports | 策略中只允许使用 memfabric

3、增加环境变量  
```shell
# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export MF_PROTOCOL=device_sdma
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
# 清理可能改变传输路径的遗留配置
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS
```
注意协议配置：
A2：
export MF_PROTOCOL=device_rdma
export MF_HYBM_RDMA_USE_HCOMM=1

A3:
A3默认使用：export MF_PROTOCOL=device_sdma
A3如使用device_rdma使用环境变量：MF_STORE_PROTOCOL=device_rdma，环境需要有ROCE网络

A5: 
export MF_PROTOCOL=device_urma

4、启动参数修改  
```shell
  --disaggregation-transfer-backend mooncake \
```

# 附
## Mooncake（MemFabric版）完整指南
https://memfabric-hybrid.readthedocs.io/zh-cn/latest/wiki/user_guide/integration/Mooncake-MemFabric-Guide/
## Mooncake 安装包
https://github.com/kvcache-ai/Mooncake/releases  
取包：mooncake_transfer_engine_memfabric-0.3.14-cp312-cp312-manylinux_2_35_aarch64.whl


