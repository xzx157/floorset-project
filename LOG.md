# 仓库操作日志

本文件记录实际仓库操作与执行命令；GUIDE.md 维护当前使用方式，reports/ 保存实验结果。日期采用北京时间。

## 记录约定

- 每次工作记录目的、操作目录、改动文件、执行命令、检查结果和发布状态。
- 建议命令与已执行命令分开；不记录 token、密码或其他凭据值。
- 下列历史内容根据已执行操作整理，复合命令按用途拆分；较长的一次性 Python 探针说明其实际调用和输出，不伪装成可直接重放的命令。
- 原始评测命令和退出码另见 reports/baseline_smoke_20261011.json；本地原始输出按实验目录保存。

## 2026-10-11：初始化、基础测试、迁移与首次发布（历史整理）

### 操作索引

| 顺序 | 实际操作 | 目的与说明 |
|---|---|---|
| 1 | 检查外层目录、Git 状态、目录层级中的 AGENTS.md | 避免覆盖现有研究文件；本次未发现适用的 AGENTS.md |
| 2 | `git ls-remote https://github.com/IntelLabs/FloorSet.git HEAD refs/heads/main` | 确认官方 main 当前提交与此前分析版本一致 |
| 3 | `git clone --depth 1 https://github.com/IntelLabs/FloorSet.git floorset-project` | 建立独立本地仓库，并保留全部官方文件和许可证 |
| 4 | `git remote rename origin upstream` | 将官方来源明确标为上游 |
| 5 | 复制 `optimizer_template.py` 为 `my_optimizer.py` | 建立我们自己的算法入口，当前字节完全相同 |
| 6 | 统计仓库自带验证文件 | 发现 100 个样例、200 个 `.pth` 文件，合计 266,800,092 字节，无需额外下载验证包 |
| 7 | 用本地 Python 3.12 创建 `.venv` | 原系统环境未安装比赛依赖，独立环境便于复现 |
| 8 | 从 PyTorch CPU 索引安装 torch，再安装比赛依赖清单 | 当前不需要 GPU，也不运行训练示例 |
| 9 | 追加 `.gitignore`，增加运行与基础测试脚本 | 排除环境和大输出；固定种子并控制线程；原样调用官方程序 |
| 10 | 执行基础集成测试并记录实际结果 | 接口检查，以及小、中、大三个真实样例的求解、保存、重评分 |
| 11 | 保存环境快照、原始日志、JSON 和结果摘要 | 以后可以检查“使用什么环境、执行什么命令、得到什么结果” |
| 12 | 核对官方文件差异和基线哈希 | 确认只有项目附加文件和忽略规则发生变化，官方算法及评测器保持原样 |
| 13 | 建立 `project/baseline` 开发分支 | 后续在项目分支保存实验进展，保留 `upstream/main` 作为官方对照 |
| 14 | 对已保存布局再次调用官方检查函数，导出完整诊断 | 未重新求解；核对不合法原因，补充尺寸/预放置违反计数与软约束计数 |
| 15 | 将整个仓库从最初研究目录移动到 `final_project/workarea/floorset-project` | 遵照新的目录要求，保留 `.git`、`.venv`、数据、代码和日志 |
| 16 | 重新生成虚拟环境配置、激活脚本与 14 个 console entry points，以及 pip 别名 | Windows 启动脚本可能包含绝对路径；修复这些路径，保留已安装包 |
| 17 | 再次执行 `pip check`，复验接口与 test ID 0 的求解/保存/重评分 | 验证新位置可运行，输出位于 `reports/manual/migration/` |
| 18 | 补齐官方历史，将旧报告的文件路径改为仓库相对表示 | GitHub 可查看来源历史；历史报告保持原测量值，仅整理文件定位方式 |
| 19 | 用现有 Git 凭据确认账号 `xzx157`，创建私有项目仓库并配置 `origin` | 不把凭据写进代码、日志或仓库；环境与原始运行输出不推送 |
| 20 | 提交项目文件并推送 `project/baseline`，核对远端提交与本地一致 | 远端默认分支使用项目基线分支，以后可以从 GitHub 克隆 |

### 已执行命令：获取官方代码与建立基线

最初在研究资料目录 `C:\Users\zixiang\OneDrive\文档\ChatGPT\芯片设计自动化` 执行，后续切入当时的 `floorset-project`。以下为实际命令按工作目录拆分后的记录：

```powershell
git status --short
git ls-remote https://github.com/IntelLabs/FloorSet.git HEAD refs/heads/main
git clone --depth 1 https://github.com/IntelLabs/FloorSet.git floorset-project
```

在当时的项目根目录执行：

```powershell
git rev-parse HEAD
git remote rename origin upstream
Copy-Item -LiteralPath iccad2026contest/optimizer_template.py -Destination iccad2026contest/my_optimizer.py
New-Item -ItemType Directory -Force docs,scripts,reports | Out-Null
Get-FileHash iccad2026contest/optimizer_template.py,iccad2026contest/my_optimizer.py -Algorithm SHA256
git ls-files LiteTensorDataTest | Measure-Object
Get-ChildItem -LiteralPath LiteTensorDataTest -Recurse -File | Measure-Object Length -Sum
```

结果：官方提交 `aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa`；200 个验证文件，共 266,800,092 字节；两个算法文件 SHA-256 同为 `24bb34ad4935a671c23abee33de7780956212787de57a9652fce66c41de638e3`。

通过文件编辑工具追加 `.gitignore`、创建 `scripts/run_baseline.py`、`scripts/smoke_test.py` 和最初的 `GUIDE.md`。没有修改官方算法与评测器。使用 `rg`、`Get-Content` 阅读依赖、数据加载器、模板及评测函数。

### 已执行命令：环境与基础测试

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
& '.\.venv\Scripts\python.exe' -m pip install --disable-pip-version-check -r iccad2026contest/requirements.txt
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' scripts/smoke_test.py
git switch -c project/baseline
git diff --check
```

结果：Python 3.12.10，torch 2.14.1+cpu；依赖检查通过；21、70、120 模块三个样例的接口、求解、保存、重评分流程通过，三个布局均因硬约束违反而不合法。实际子进程命令、退出码和耗时完整记录在 [基线机器记录](reports/baseline_smoke_20261011.json)。

另外通过 `python -` 执行一次性 Python 代码：

- 调用 `subprocess.check_output([虚拟环境解释器, '-m', 'pip', 'freeze'])`，保存 `docs/environment-windows-cpu.txt`。
- 用官方 `ContestEvaluator._extract_baseline()` 与 `evaluate_solution()` 检查已保存布局，导出 `reports/smoke/diagnostics.json` 和基线摘要；没有重跑求解器。
- 用 `ast.parse` 检查两个运行脚本，用正则检查 Markdown 本地链接、代码围栏，核对算法字节与上游差异。

这些临时探针通过标准输入执行，未作为项目算法加入仓库。实验结果见 [基线报告](reports/BASELINE_SMOKE_20261011.md)。

### 已执行操作与命令：迁到指定 workarea

源目录与目标目录先通过 `Resolve-Path` 校验，确认目标位于 workarea 且目标项目目录不存在，然后执行：

```powershell
Move-Item -LiteralPath $sourcePath -Destination $destinationPath
python -m venv (Join-Path $destinationPath '.venv')
```

当时 `$sourcePath` 为旧研究目录下的 `floorset-project`，`$destinationPath` 为 `C:\Users\zixiang\OneDrive\Desktop\final_project\workarea\floorset-project`。整个项目随 `.git`、`.venv`、数据和日志移动，旧项目路径随后检查为不存在。

在新项目根目录，通过 `python -` 执行以下环境启动入口修复代码：

```python
import importlib.metadata as metadata
import sys
from pathlib import Path
from pip._vendor.distlib.scripts import ScriptMaker
scripts = Path(sys.executable).parent
maker = ScriptMaker(None, str(scripts))
maker.executable = sys.executable
maker.clobber = True
maker.variants = {''}
for ep in metadata.entry_points(group='console_scripts'):
    maker.make(f'{ep.name} = {ep.value}')
for alias in ('pip3', f'pip{sys.version_info.major}.{sys.version_info.minor}'):
    maker.make(f'{alias} = pip._internal.cli.main:main')
```

结果：重新生成 14 个控制台入口与 pip 别名，避免入口包含旧目录。随后执行：

```powershell
& '.\.venv\Scripts\pip.exe' --version
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' scripts/smoke_test.py --case-ids 0 --report-dir reports/manual/migration
git fetch --unshallow upstream
git rev-parse --is-shallow-repository
git rev-list --count HEAD
git check-ignore .venv/Lib/site-packages/torch/__init__.py reports/manual/migration/summary.json reports/smoke/summary.json
```

结果：迁移复验通过；旧目录不存在；仓库不再是浅克隆，当时官方历史为 126 个提交；环境和原始输出被忽略。历史机器报告中的绝对路径整理为 `<REPO_ROOT>/...`，测量值没有变化。详见 [迁移复验报告](reports/MIGRATION_CHECK_20261011.md)。

### 已执行操作与命令：GitHub 首次发布

最初检查 `gh auth status` 发现本机没有 GitHub CLI，随后使用现有 Git Credential Manager 凭据。通过一次性 Python 程序执行 `git credential fill` 并在内存中获取身份验证信息，调用 GitHub REST API；没有输出或保存凭据值。

实际 API 操作：

| 请求 | 结果 |
|---|---|
| `GET https://api.github.com/user` | 确认账号为 `xzx157` |
| `GET /repos/xzx157/floorset-project` | 初始返回 404，同名仓库不存在 |
| `POST /user/repos`，`name=floorset-project`、`private=true`、`auto_init=false` | 创建私有空仓库成功 |
| 推送后 `GET /repos/xzx157/floorset-project` | 私有属性正确，默认分支为 `project/baseline` |
| `GET /repos/xzx157/floorset-project/git/ref/heads/project/baseline` | 远端提交号与本地一致 |
| `GET /repos/xzx157/floorset-project/contents/GUIDE.md?ref=project%2Fbaseline` | 远端 guide 与本地一致，包含 3 张 Mermaid 图 |

提交与发布的关键命令：

```powershell
git add .gitignore GUIDE.md docs scripts iccad2026contest/my_optimizer.py reports/BASELINE_SMOKE_20261011.md reports/baseline_smoke_20261011.json reports/MIGRATION_CHECK_20261011.md
git diff --cached --check -- . ':!iccad2026contest/my_optimizer.py'
git commit -m 'Add reproducible official baseline setup and project guide'
git remote add origin https://github.com/xzx157/floorset-project.git
$env:GIT_TERMINAL_PROMPT='0'
$env:GCM_INTERACTIVE='never'
git push -u origin project/baseline
git ls-remote origin refs/heads/project/baseline
git status --short
```

结果：首次项目提交 `f41a908c3c88fd8add3bd8ed5c87958673527fde`，已推送到私有仓库 <https://github.com/xzx157/floorset-project>；工作区干净。原样复制的官方模板包含行尾空格，全量暂存空白检查会报告这些继承内容，因此保留模板原样，对其他项目文件的空白检查通过。

## 2026-10-11：调整 guide 职责，独立维护操作日志

### 目的与改动

按用户要求：第 6 节改为从 GitHub 下载并部署；第 4 节改为 `my_optimizer.py` 输入输出分析及修改后的验证测试指南；将原第 5 节的操作历史移入独立 `LOG.md`。

工作目录：`C:\Users\zixiang\OneDrive\Desktop\final_project\workarea\floorset-project`。

改动文件：`GUIDE.md`、`LOG.md`。基线、官方评测器、运行脚本、依赖和数据均保持不变。

### 已执行的检查与编辑

```powershell
git status --short
git branch --show-current
rg --files -g AGENTS.md -g '*GUIDE*' -g '*LOG*'
Get-Content -LiteralPath GUIDE.md
Get-Content -LiteralPath scripts/smoke_test.py -TotalCount 175
Get-Content -LiteralPath reports/MIGRATION_CHECK_20261011.md
git remote -v
Get-Content -LiteralPath .gitignore
```

还用 `Get-Content` 检查了官方评测器中的线长、合法性检查和 `MyOptimizer.solve()`，通过 `python -` 读取实际 test ID 0 和 99 的输入张量形状。结果已写入 guide 第 4.1 节，未运行优化算法。两例连接数分别为 44/85 和 7056/3524，因此解释了连接规模也会影响耗时。

编辑方式：保留现有目录图和 3 张 Mermaid 图，重写第 4/6 节，并把历史操作表移入 `LOG.md`。首次组装命令因嵌套 PowerShell here-string 解析失败，未写入文件；改用临时 Markdown 片段拼接后成功。片段文件 `docs/.guide-section4.tmp.md`、`docs/.guide-section6.tmp.md` 随后通过以下命令删除，没有加入 Git：

```powershell
Remove-Item -LiteralPath 'docs/.guide-section4.tmp.md','docs/.guide-section6.tmp.md'
git status --short
```

### 已执行命令：逐条验证新版 guide

先用 PowerShell 的 `System.Management.Automation.Language.Parser.ParseInput()` 解析 guide 全部 `powershell` 代码块，15 个块均无语法错误。随后直接从第 4 节提取前 5 个命令块执行，把示例输出目录 `exp001_case0` 替换为独立的 `guide_verify_20261011`，没有手工另写一套测试逻辑。

实际执行的语法与接口命令：

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& '.\.venv\Scripts\python.exe' -m py_compile iccad2026contest/my_optimizer.py
& '.\.venv\Scripts\python.exe' scripts/run_baseline.py --threads 2 --seed 20261011 -- --validate iccad2026contest/my_optimizer.py
```

实际执行的单例命令沿用 guide 4.5 中的路径变量，在 `reports/manual/guide_verify_20261011/` 作为当前目录时运行：

```powershell
& $projectPython $runnerPath --threads 2 --seed 20261011 -- --evaluate $optimizerPath --test-id 0 --data-path $repoRoot --save-solutions --output result.json
& $projectPython $runnerPath --threads 2 --seed 20261011 -- --score my_optimizer_solutions.json --data-path $repoRoot --output rescore.json
```

两条命令之间和之后，执行 guide 4.6 的两个 Python here-string，检查 `error`、输出长度、四列格式、有限数字、正宽高，以及重评分合法性/成本一致。提取后实际执行的完整命令已保存在本地 `reports/manual/guide_verify_20261011/doc_commands.ps1`；此目录由 Git 忽略。

另外执行：

```powershell
& '.\.venv\Scripts\python.exe' -m pip check
git diff --check
git diff --stat
git ls-remote origin refs/heads/project/baseline
git status --short
```

通过一次性 Python 检查两份文档的链接、围栏配对、Python 示例语法、章节标题、3 张 Mermaid 图，以及 `my_optimizer.py` 与官方模板逐字节一致。

结果：所有文档检查通过；官方接口通过；21 模块真实样例求解、保存、重新评分完成，输出格式正确，成本及合法性前后一致。布局仍因原始基线硬约束问题不合法，成本为 10；重叠与面积违反均为 0。环境依赖检查通过。没有重新安装依赖、克隆另一份仓库、运行全部 100 例或更改算法。

### 提交与同步

本次基于首次项目提交 `f41a908c3c88fd8add3bd8ed5c87958673527fde`，只提交 `GUIDE.md` 与 `LOG.md`。同步使用以下命令；发布完成后核对本地 HEAD 与远端分支一致、工作区干净：

```powershell
git add GUIDE.md LOG.md
git diff --cached --check
git diff --cached --stat
git commit -m 'Restructure guide and separate repository operation log'
git push origin project/baseline
git rev-parse HEAD
git ls-remote origin refs/heads/project/baseline
git status --short
```

本条不记录包含自身内容的提交哈希；以 `git log -1` 或 GitHub 分支提交记录为准。

### 同步过程中的网络问题与处理

文档主提交为 `96f0c60`。本地提交成功，但第一次 `git ls-remote` 和随后 `git push` 遇到 `Recv failure: Connection was reset`；重试以下命令仍无法直连 GitHub 443 端口：

```powershell
git -c http.version=HTTP/1.1 push origin project/baseline
```

随后通过 `python -` 中的 `urllib.request.urlopen()` 检查 `https://github.com` 和 `https://api.github.com`，均返回 HTTP 200；`urllib.request.getproxies()` 确认 Windows 已配置系统 HTTPS 代理，而当前 Git 进程没有代理环境变量。

采用系统现有代理，仅传给本次 Git 子进程，不修改全局 Git 配置，也不记录代理地址或认证值。实际同步使用的 Python 主体如下，通过 `.venv\Scripts\python.exe -` 执行：

```python
import os, subprocess, urllib.request
proxies = urllib.request.getproxies()
proxy = proxies.get('https') or proxies.get('http')
assert proxy, 'Expected an existing system proxy'
env = os.environ.copy()
env.update(HTTPS_PROXY=proxy, HTTP_PROXY=proxy,
           GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
subprocess.run(['git', 'push', 'origin', 'project/baseline'], env=env, check=True)
remote = subprocess.check_output(
    ['git', 'ls-remote', 'origin', 'refs/heads/project/baseline'],
    env=env, text=True).split()[0]
local = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
assert remote == local
```

网络诊断补充使用单独日志提交保存，再连同文档主提交推送；发布结果以本地/远端 SHA 一致及干净工作区为准。上述失败未改变算法、依赖或实验结果。
