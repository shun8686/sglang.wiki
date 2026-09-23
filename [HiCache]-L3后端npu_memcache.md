# MemCache 介绍
MemCache是NPU上基于MemFabric的分布式缓存系统，提供高性能分布性内存池。SGLang上作为L3 KV Cache后端，用于保存和复用KV cache。

# MemCache 安装
发布镜像自带MemCache，也可自行安装：
```bash
pip install memcache_hybrid
```

# MemCache 部署
启动命令：
```python
python -m sglang.srt.mem_cache.storage.ascend_memcache.start_meta_service --config_path "metaservice_config.json"
```
metaservice_config.json
```json
{
    "meta_service_url": "tcp://127.0.0.1:5000",
    "config_store_url": "tcp://127.0.0.1:6000",
    "metrics_url": "http://127.0.0.1:8000"
}
```
# SGLang 开启L3 hicache

* 开启L1 cache需要去掉参数--disable-radix-cache
* 开启L2 cache需：
  * 在P节点增加参数：
```shell
--enable-hierarchical-cache
--hicache-io-backend kernel_ascend
```
* 开启L3 cache需：
  * 启动memcache：参考章节：MemCache部署
  * 在P节点增加参数：
```shell
--hicache-storage-backend npu_memcache
--hicache-storage-backend-extra-config '{"meta_service_url":"tcp://127.0.0.1:5000", "config_store_url":"tcp://127.0.0.1:6000", "log_level":"info", "world_size":256, "protocol": "device_sdma", "prefetch_threshold": 1, "dram_size": "50GB"}'
```
  * protocol：A3 上使用device_sdma，A5上使用device_urma
    
# 代码
kernel：https://github.com/sgl-project/sgl-kernel-npu/pull/713
sglang：https://github.com/sgl-project/sglang/pull/36188

# 相关资料
- [Ascend MemCache Introduction](https://gitcode.com/Ascend/memcache/blob/master/README.md)
- [Ascend MemCache Config Guide](https://gitcode.com/Ascend/memcache/blob/master/docs/memcache_config.md)
- [Ascend MemCache Python API](https://gitcode.com/Ascend/memcache/blob/master/docs/memcache_python_api.md)
- [SGLang HiCache Design](https://docs.sglang.io/advanced_features/hicache_design.html)
- [Ascend MemFabric](https://gitcode.com/Ascend/memfabric_hybrid)
- [Ascend MemCache](https://gitcode.com/Ascend/memcache)
