# v073 官方入口兼容的短几何预算

算法为内部筛选的v069：原Transformer权重、FP32不freeze脚本、完整初始连续迭代；位置QP缩至0.004+0.0005N秒、精确HPWL最多1轮、按需形状预算0.0007N秒，原轴向滑动、残余修复、ECBL与硬检查不变。

原官方验证器枚举模块中的优化器类时会先遇到直接导入的辅助基类。入口只导入实现模块并暴露本地MyOptimizer，避免辅助类被误当正式入口。未改任何已测算法。CONFIG.json与v069字节一致，实际父类读取v069冻结配置。

固定质量参照v057，R=1布局成本均值增幅最多5%，主时间情景总体成本必须下降。


## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。

- `PUBLIC_EVIDENCE.json`：三轮完整公开验收、最终状态和报告路径。

## 公开验收结果

本版为当前采用入口。最终同机三轮100题均值53.471秒、R=1成本1.035156、主情景估分0.816479；相对固定v057质量+0.342%、耗时-24.18%。 详见project/model_test/loop_opt/a100/final_loop_20261204_001813/RESULTS.md。

部署状态更新：本文件此前“当前采用”指其原验收时点；35秒任务后推荐改为v124，实际入口以initial_placement/SELECTED.json为准。原结果与源码保留。
