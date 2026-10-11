# 本仓库的工作约定

- 所有环境、代码及临时工作位于用户指定的 workarea；使用仓库内 `.venv`，不改全局环境。
- 算法唯一位置：`experiments/versions/<版本>/my_optimizer.py`。每版只维护该文件、`DESIGN.md` 和 `runs/`，不创建 source、drafts 或 iccad2026contest 下的算法副本。
- 新版先创建版本目录并写明设计、算法来源和局限。已经留下测试记录的算法代码不可覆盖；改算法须新建下一版本。
- 所有真实样例验证统一执行 `scripts/test_optimizer.py --optimizer experiments/versions/<版本>/my_optimizer.py --case-ids ...`。快照默认保留在同版本 runs/；需要临时验证时显式 `--no-snapshot`。不得另建评测入口或自定义结果目录。
- 默认顺序测试、2 个 CPU 计算线程；基本测试优先 0、49、99。需要验收合法性时加 `--require-feasible`。区分流程通过、布局合法和质量改进。
- 官方模板、评分代码与公开数据保持原样；算法只能使用 solve 参数，不能读取标签或隐藏参考答案。
- `GUIDE.md` 和 `experiments/README.md` 维护当前使用方式；`LOG.md` 单独记录实际改动、命令与结果。每版 DESIGN 记录原理和测试观察，总索引由脚本更新。
- 只将代码、方案、配置/摘要/诊断提交 Git。原始坐标、完整评分和日志留在 runs/ 本地；历史实测结果不覆盖。
