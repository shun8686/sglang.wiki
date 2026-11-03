# 测试脚本修改

1、去掉老方案的MF环境变量ASCEND_MF_STORE_URL  

2、创建配置文件memfabric_tent.json  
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

3、增加环境变量  
```shell
# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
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
