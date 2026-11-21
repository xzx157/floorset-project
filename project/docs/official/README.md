# 官方 Alpha 时间数据

原样保存 ICCAD 2026 Problem C 发布的公开 Alpha 逐例历史时间中位数。来源为[赛事 Problem C 页面](https://www.iccad-contest.org/2026/Problems.html)链接的[官方 CSV](https://drive.google.com/file/d/1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD/view)，本项目于 2026-11-21 核对。

CSV 包含 100 行，`test_id=0..99` 对应公开 `config_21..120`；`median_runtime_s` 为本次参考估分使用的分母，`max_s` 不参与公式。SHA-256 为 `804c3432febb88a8f8ee0a8c0ede4b4598a5cf3c109d68de6a6ca86f05d211bd`，按原始字节保护。

这是固定历史中位数，不能代表新一轮参赛提交后的实际中位数；测量机器不同也会影响结果。隐藏 Beta 用例与公开 Alpha 不同，因此不使用 Beta 时间。参考估分不能称为组织方榜单成绩。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [README.md](README.md) | 来源、映射、字节指纹和使用范围 |
| [alpha_median_runtimes.csv](alpha_median_runtimes.csv) | 官方原始 Alpha 时间表，未改值 |
| [score_report.py](../../scripts/score_report.py) | 核对 100 例映射、非负坐标，调用原官方公式并输出逐例因子 |
