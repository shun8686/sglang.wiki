Sglang容器内执行如下命令，启动memcache
```shell
python -m sglang.srt.mem_cache.storage.npu_memcache.start_meta_service --config_path metaservice_config.json
```
日志打印：
2026-09-21 06:49:25.248660 INFO [209-209][MMC mmc_meta_service_process.cpp:197 ResolveAllUrlDomains] start resolving all URL domains.
2026-09-21 06:49:25,248 [INFO] npu_memcache.start_meta_service: MetaService setup succeeded with config=metaservice_config.json
Meta service log level 1, log path: /var/log/memcache_hybrid/logs/mmc-meta.log, audit log path: /var/log/memcache_hybrid/logs/mmc-meta-audit.log, log rotation file size: 20971520, log rotation file count: 50

metaservice_config.json
```json
{
    "meta_service_url": "tcp://127.0.0.1:5000",
    "config_store_url": "tcp://127.0.0.1:6000",
    "metrics_url": "http://127.0.0.1:8000",
    "log_level": "info"
}
```