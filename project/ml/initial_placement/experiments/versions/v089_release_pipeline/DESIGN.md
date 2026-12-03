# v089：冻结配置的发布入口

该入口合并了内部候选 v088 的构造路径，避免 v074→v080→v083 多层配置覆盖。数学流程仍为 v020 关系 Transformer、共享形状解码、连续优化、面积锥合法化、位置 QP、一次精确线长面积锥、滑动/接触修复和有限 ECBL 交换。默认不追加形状邻域。网络权重、输入编码和输出顺序不变。

首起点为0；仅首起点没有合法候选时追加17、41。连续优化三段上限为60/90/110。位置QP预算0.004+0.0005N秒；精确锥一次、0.0028N秒。所有硬合法检查保留。预算并不保证精确耗时，因为矩阵装配和进行中的求解有开销；实际完整solve是验收依据。软约束仍按官方统计。此版本先作内部复核，再冻结公开验收。


本目录CONFIG在独立72题超出5%质量限额，未采用；v093只复用model.py/output.py构造帮助函数并使用通过复核的v083配置。

## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `model.py`：同一FP32权重的未freeze TorchScript及预热。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `output.py`：私有首起点策略、失败恢复与合法化绑定。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
