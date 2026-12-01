# 启动mooncake服务
在一个prefill节点启动
```shell
mooncake_master \
    --rpc_address=0.0.0.0 \
    --rpc_port=50051 \
    --metrics_host=127.0.0.1 \
    --metrics_port=9003 \
    --eviction_high_watermark_ratio=0.95
```
# 服务配置
只需要给Prefill加  
```shell
export MC_USE_TENT=1
export MF_PROTOCOL=device_sdma
export MF_STORE_PROTOCOL=device_sdma
export MF_TRANSFER_TIMEOUT=10000
export MC_TENT_CONF=/tmp/memfabric_tent.json
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0


# 启动参数加
        --enable-cache-report
        --enable-hierarchical-cache
        --hicache-size 1.2
        --hicache-io-backend kernel_ascend
        --hicache-mem-layout page_first
        --hicache-write-policy write_through
        --hicache-storage-prefetch-policy wait_complete
        --hicache-storage-backend mooncake
        --hicache-storage-backend-extra-config '{"master_server_address":"127.0.0.1:50051","master_metrics_port":9003,"metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend","global_segment_size": "16gb", "local_hostname": "127.0.0.1","extra_backend_tag": "pd-1p1d-glm52"}'

```
注意一：  
1、对于多prefill节点，master_server_address的IP改成实际的POD IP;  
2、global_segment_size的大小是所有rank的总大小，根据实际调整，过大可能host内存不够；  
3、local_hostname可根据实际填写POD IP；  
4、extra_backend_tag 按需修改，无特殊要求；  

注意二：  
建议的配置  
```shell
# HiCache sync groups are built over a world HCCL domain right after, so
# the default 120s connect timeout would expire on the early ranks.
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800

# Store setup blocks a scheduler for minutes; the 300s default would keep
# dumping thread stacks instead of letting startup finish.
# prefill和decode都加上
    --watchdog-timeout 9000

# router 启动参数增加：
    --request-timeout-secs 7200
```

/tmp/memfabric_tent.json  
每个prefill节点都要有
```json
{
    "metadata_type": "p2p",
    "rpc_server_hostname": "127.0.0.1",
    "rpc_server_port": 0,
    "log_level": "info",
    "transports": {
        "memfabric": {"enable": True},
        "ascend_direct": {"enable": False},
        "rdma": {"enable": False},
        "tcp": {"enable": False},
        "shm": {"enable": False},
        "gds": {"enable": False},
        "hp_tcp": {"enable": False},
        "fabric": {"enable": False},
        "mnnvl": {"enable": False},
        "nvlink": {"enable": False},
    },
    "policy": [
        {
            "name": "default_memory",
            "segment_type": "memory",
            "transports": ["memfabric"],
        }
    ],
}
```
rpc_server_hostname改成实际POD IP