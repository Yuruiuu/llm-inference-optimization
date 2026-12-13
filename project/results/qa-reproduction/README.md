# 复现验证凭据

- `offline-receipt.json` 为 `scripts/verify_archive.py` 的离线复算结果。
- `environment-recheck.txt` 记录同一 A100 主机在独立解包目录中新建 CPython 3.10 venv、用原缓存 wheel 和提交包 SHA-256 锁安装、运行 pip check 和导入 CUDA 扩展、校验现有模型以及重建原始负载清单的结果。生成的 `requests.jsonl` 和 `manifest.json` 与归档逐字节相同。
- `smoke-test.json` 和 `live-replay/` 来自新解包的脚本对现有服务的实测。确认了健康、模型列表、单条生成、流式结束、四路并发和非法请求状态。首段突发的 3 条短请求和 5 条长请求全部成功。该次仅核验链路，8 条都未满足双时延目标，性能表采用正式对照。
- 全新机器的公网下载、完整性能矩阵复测需要按 README 执行。上述复现验证使用同一 A100、已缓存依赖和模型。
