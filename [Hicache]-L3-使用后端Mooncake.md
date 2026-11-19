# 启动mooncake服务
在一个prefill节点启动
```shell
mooncake_master --rpc_address=127.0.0.1 \
    --rpc_port=50290 \
    --metrics_host=127.0.0.1 \
    --metrics_port=19290 \
    --eviction_high_watermark_ratio=0.95
```
# 服务配置
```shell
export MF_PROTOCOL=device_sdma
export MF_STORE_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF=/tmp/memfabric_tent.json"
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0
export MF_TRANSFER_TIMEOUT=10000

        --enable-cache-report
        --enable-hierarchical-cache
        --hicache-size 2
        --hicache-io-backend kernel_ascend
        --hicache-mem-layout page_first
        --hicache-write-policy write_through
        --hicache-storage-prefetch-policy wait_complete
        --hicache-storage-backend mooncake
        --hicache-storage-backend-extra-config '{"master_server_address":"127.0.0.1:50290","master_metrics_port":19290,"metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend","global_segment_size": "16gb", "local_hostname": "127.0.0.1","extra_backend_tag": "pd-1p1d-glm52"}'

```

