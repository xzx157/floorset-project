# v160 的 A100 验证证据

[公开验证报告](../README.md) 汇总三轮完整测量。[逐题数据](RESULTS.md) 直接指向每一轮的评分表。v160 在原始测量记录中的键为 `candidate_v160`，批次为 `v160_20261216_matched`。汇总只采用该键下的三轮数据，保持原始测量文件和指纹不变。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [v160.json](../v160.json) | 发布版指标和测量来源 |
| [RESULTS.md](RESULTS.md) | 三轮数据表与核对方式 |
| [HARDWARE.json](HARDWARE.json) | 设备、CPU 与驱动记录 |
| [ASSET_PROVENANCE.json](ASSET_PROVENANCE.json) | 动作策略文件来源、字节数与 SHA-256 |
| [PLAN.json](PLAN.json) | 事前固定的权重、种子、线程和时间情景 |
| [config.json](a100/v160_20261216_matched/config.json) | 软件环境、配置、源码、数据和后端指纹 |
| [TIME_FACTORS.json](a100/v160_20261216_matched/TIME_FACTORS.json) | 逐轮 Q、P、T、时间修正和触底权重 |
| [initialization.json](a100/v160_20261216_matched/initialization.json) | 独立构造耗时、进程时间及显存 |
| [monitor.json](a100/v160_20261216_matched/monitor.json) | GPU 占用及主机负载采样 |
| [SOURCE_AUDIT.json](a100/v160_20261216_matched/SOURCE_AUDIT.json) | 测量时源码与 Git 对象的审核记录 |
| [run_a100.py](run_a100.py) | 原测量批次的调度、文件核验和监控 |
| [summarize.py](summarize.py) | 原批次逐题重评分和测量一致性核验 |
| [init_audit.py](init_audit.py) | 独立进程构造耗时测量 |
| [job.py](job.py) | 设备锁、资源记录及进程退出状态 |

原批次脚本绑定测量时的硬件、源文件和完整坐标。普通环境复现 v160 时使用[运行指南](../../GUIDE.md)，无需取得原计算节点或原始坐标日志。
