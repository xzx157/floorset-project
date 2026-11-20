# 2026-11-20 自有内容目录整理

本文记录首次把自有文件移入 `project/` 的目录状态。当时的 `experiments/` 和 `reports/` 后来迁入 `project/traditional/`。当前目录见[项目首页](../README.md)。

全部自有内容移入 project/：AGENTS.md、GUIDE.md、LOG.md、docs/、scripts/、tests/、experiments/、reports/ 以及自有 Git 属性与忽略规则。完整本地原始结果随目录搬移。

官方源码、README、LICENSE、依赖和公开数据不搬动。根 .gitignore 恢复官方内容；本地环境和数据下载的根目录忽略规则放入 .git/info/exclude。Git 元数据与现有 .venv 留在根目录，避免破坏环境入口。

统一测试脚本区分仓库根目录（官方代码和数据）与 project/（版本、索引和临时结果）。冻结算法、所有历史 runs 和历史报告的数值保持不变。历史 JSON 中的路径及代码指纹不重写，新的测试记录使用新路径与新测试脚本指纹，不能据此与历史记录视作同一对比组。

reorganization-manifest.json 保存迁移前自有文件与官方文件的 SHA256。当前使用方式以 GUIDE.md 为准；LOG.md 中以前的命令是当时执行记录。

本次未修改算法策略，不建立新算法版本，也不提交或推送 Git。
