# 启动memcache
在一个P节点启动memcache

Sglang容器内执行如下命令，启动memcache
```shell
python -m sglang.srt.mem_cache.storage.npu_memcache.start_meta_service --config_path metaservice_config.json
```

metaservice_config.json
```json
{
    "meta_service_url": "tcp://127.0.0.1:5000",
    "config_store_url": "tcp://127.0.0.1:6000",
    "metrics_url": "http://127.0.0.1:8000",
    "log_level": "info"
}
```

# 启动Prefill
增加参数
```shell
  --hicache-storage-backend npu_memcache \
  --hicache-storage-backend-extra-config '{"meta_service_url":"tcp://127.0.0.1:5000", "config_store_url":"tcp://127.0.0.1:6000", "log_level":"info", "world_size":256, "protocol": "device_sdma", "dram_size": "1GB"}'
```
* protocol：A3上使用device_sdma，A5上使用device_urma


