# 本仓库的工作约定

- 所有环境、代码及临时工作位于用户指定的 workarea；使用仓库内 `.venv`，不改全局环境。
- 可评测的求解器放在传统方法或初始布局阶段的 `experiments/versions/<版本>/my_optimizer.py`，每版含 `DESIGN.md` 与 `runs/`。两个学习阶段的独立训练工具分别放在 `project/ml/initial_placement/` 和 `project/ml/layout_refinement/`，各自的权重保存在本地 `checkpoints/`。
- 新版先创建版本目录并写明设计、算法来源和局限。已经留下测试记录的算法代码不可覆盖；改算法须新建下一版本。
- 所有真实样例统一使用 `project/scripts/test_optimizer.py --optimizer <版本中的 my_optimizer.py> --case-ids ...`。快照默认保留在同版本 runs/。临时验证使用 `--no-snapshot`。
- 默认顺序测试、2 个 CPU 计算线程；基本测试优先 0、49、99。需要验收合法性时加 `--require-feasible`。区分流程通过、布局合法和质量改进。
- 官方模板、评分代码与公开数据保持原样；算法只能使用 solve 参数，不能读取标签或隐藏参考答案。
- `project/README.md` 导航到两条路线。各版本 DESIGN 记录原理和测试观察，两条路线的索引由统一脚本更新。操作记录写入 `project/LOG.md`。
- 只将代码、方案、配置/摘要/诊断提交 Git。原始坐标、完整评分和日志留在 runs/ 本地；历史实测结果不覆盖。

- 自有代码与资料统一放在 project/；仓库根目录为官方源码与公开数据，.venv 和 Git 元数据是运行基础设施。所有命令默认从仓库根目录执行。
- 所有项目代码及文档改动限于 `project/`。该目录下维护中的每份 README 包含文件介绍，说明本目录的主要入口、代码职责和产生的文件。
- 已归档的算法源码和机器学习权重按指纹保护。历史记录中的路径、命令和指纹按实验当时的值保留。
