# 项目目录迁移与 GitHub 发布记录

日期：2026-10-11（北京时间）。迁移后的基础运行检查通过。

## 目录与环境

- 当前项目根目录：`C:\Users\zixiang\OneDrive\Desktop\final_project\workarea\floorset-project`。
- `.git`、代码、虚拟环境、验证数据、文档、全部本地测试输出随整个项目迁移。
- 使用 PowerShell `Resolve-Path` 验证源路径、目标路径及目标未被占用，然后通过 `Move-Item -LiteralPath` 移动；原项目目录不再保留另一份活动副本。
- Python 3.12 的系统解释器仍作为创建虚拟环境的基础解释器；项目依赖均在新目录下的 `.venv`。
- 在新位置重新运行 `python -m venv .venv` 生成配置与激活脚本，并用 pip 自带的 distlib ScriptMaker 重建 14 个控制台入口及 pip 别名，避免入口嵌入旧路径。
- `.venv/Scripts/pip.exe --version` 与 `python -m pip --version` 均指向新目录。
- `python -m pip check` 通过：`No broken requirements found.`。
- 发布前检查了文档本地链接、代码语法、基线逐字节一致和暂存文件范围。`git diff --cached --check` 在原样复制的官方模板中报告继承的行尾空格；为保持基线完全一致不做清理，其余项目改动的空白检查通过。

## 迁移后实际复验

从新仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe scripts/smoke_test.py --case-ids 0 --report-dir reports/manual/migration
```

| 检查 | 结果 |
|---|---|
| 与官方基线逐字节一致 | 通过 |
| 官方接口验证 | 通过 |
| 真实样例 ID 0，21 个模块 | 求解完成、没有运行错误 |
| 本地 solve 耗时 | 1.334 秒 |
| 保存坐标与官方重评分 | 通过，合法性和成本一致 |
| 布局合法性 | 不合法，原始基线成本仍为 10 |

完整原始记录在本地 `reports/manual/migration/summary.json`。此检查用于验证目录移动没有破坏环境和调用流程；没有重复跑此前已测试的 70/120 模块样例，也没有修改基线算法。

## GitHub 发布配置

- 账号：`xzx157`，通过现有系统 Git 凭据确认。
- 仓库：<https://github.com/xzx157/floorset-project>。
- 可见性：私有。
- 默认/开发分支：`project/baseline`。
- `origin`：`https://github.com/xzx157/floorset-project.git`。
- `upstream`：`https://github.com/IntelLabs/FloorSet.git`。
- 发布前补齐了官方历史，保留官方来源及 Apache-2.0 LICENSE。
- 提交项目代码、guide、环境版本快照和精简测试报告。虚拟环境、原始日志/坐标、未来训练数据及模型权重由 `.gitignore` 排除。官方已跟踪的公开验证数据仍随仓库推送。
- token 仅由系统凭据管理器在执行时提供，没有写入仓库、脚本或日志。
- 推送后用 `git ls-remote origin refs/heads/project/baseline` 与本地 `git rev-parse HEAD` 核对一致，并通过 GitHub API 核对私有属性、默认分支及 GUIDE.md 可读取。

## 历史结果文件

原始基线测量时间和结果保持不变。用于版本控制的 `baseline_smoke_20261011.json` 将绝对文件路径规范为 `<REPO_ROOT>/...`，以便本地迁移和 GitHub 阅读。原始日志保留实验当时的输出。
