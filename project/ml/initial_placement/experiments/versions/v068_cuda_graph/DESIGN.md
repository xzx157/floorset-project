# CUDA Graph 静态填充研究

在初始化用纯合成输入捕获256/512 token、120 module查询的原FP32网络。推理时只更新真实输入、padding和valid掩码，再重放图并裁回原模块数量。真实模块不缩小，额外token和查询不作为有效键；超出范围回退原模型。不预读任何真实测试输入。


本目录用于内部候选比较。部分入口导入辅助优化器基类，不适合作为官方类枚举入口；v073单独修正此兼容性，当前部署始终读取SELECTED.json。

## 文件介绍

- `DESIGN.md`：算法来源、采用状态与文件职责。
- `graph_model.py`：研究用填充CUDA Graph与输出恢复。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
