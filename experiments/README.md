# 算法版本与实验记录

通过 `--optimizer` 选择工作算法文件，例如 `iccad2026contest/my_optimizer.py` 或 `my_optimizer2.py`。默认保留快照（`--snapshot`），每个算法版本保存一次代码快照，每次测试保存一份独立记录；使用 `--no-snapshot` 时仅显示终端结果，结束后清理本次临时文件，不新增版本、运行或索引记录。先从 [INDEX.md](INDEX.md) 找已保留的版本和结果，再进入对应目录。

```text
experiments/                              小文件随 Git 提交
├─ README.md / INDEX.md                   规则与自动生成的结果索引
├─ DESIGN_TEMPLATE.md                     新设计说明模板
├─ drafts/                               可编辑的设计草稿
│  └─ v000_baseline.md
└─ versions/
   └─ v000_baseline/                      一个算法版本
      ├─ DESIGN.md                       当前版本设计说明，可继续补充观察
      ├─ manifest.json                   代码清单、SHA256、来源 Git 状态
      ├─ source/                         算法、官方评分/读取代码、附属配置快照
      │  ├─ iccad2026contest/my_optimizer.py
      │  ├─ iccad2026contest/iccad2026_evaluate.py
      │  └─ …                            官方依赖；不复制验证/训练数据
      └─ runs/
         └─ 算法名__cases_用例__日期_时间_seed种子/  同一版本可以有多次测试
            ├─ README.md                 本次测试入口及备注
            ├─ DESIGN.md                 本次运行时的设计说明副本
            ├─ config.json               样例/种子/线程、环境与数据指纹、对比组
            ├─ summary.json              成败、合法率、成本、耗时与失败原因
            └─ diagnostics.json          官方约束诊断；失败过早时不会生成

reports/experiments/                      原始大输出仅留本地，不纳入 Git
└─ v000_baseline/算法名__cases_用例__日期_时间_seed种子/
   ├─ result.json / solutions.json / rescore.json
   └─ summary.json / diagnostics.json / run.log
```

**版本号建议**：`v000_baseline`、`v001_fixed_shapes`、`v002_preplaced`。使用小写英文、数字、下划线、连字符，最长 64 字符。名称说明这版尝试什么，不代表测试已成功。不要给每个随机种子建立一个算法版本。

## 日常使用

只需指定算法、用例和快照开关即可运行，例如（换成其他 `.py` 文件前应先创建该文件）：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer iccad2026contest/my_optimizer.py --case-ids 0 49 --snapshot
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer iccad2026contest/my_optimizer.py --case-ids 0 --no-snapshot
```

省略快照开关默认保留。结果运行名如 `my_optimizer__cases_0-49__20261011_171500_123456_seed20261011`，其中 `0-49` 表示选中的两个 ID；全部样例写为 `cases_all100`。较长的选择会缩写并附指纹，完整 ID 顺序在 `config.json`/`summary.json` 中。时间区分同算法同用例的重复测试。旧记录原名保留。

以下命令从仓库根目录运行。首次注册版本时可从模板创建设计草稿，填写“问题、方法/参数、相对上一版的变化、验证计划”后，用 `--design` 绑定设计文件：

```powershell
Copy-Item experiments/DESIGN_TEMPLATE.md experiments/drafts/v001_fixed_shapes.md
# 编辑草稿及 my_optimizer.py 后执行；下面的 v001 是未来版本示例
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --version v001_fixed_shapes --design experiments/drafts/v001_fixed_shapes.md --case-ids 0 --note '首次验证固定尺寸保护'
```

同一份代码做更多测试，沿用版本号，不再传 `--design`；每次自动创建新的运行编号：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --version v001_fixed_shapes --seed 42 --note '更换随机种子复验'
```

工作文件已经继续修改时，直接重跑保存的旧版本：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --from-version v000_baseline --case-ids 0 --note '重跑归档基线'
```

`--version` 会先核对工作代码和该版本的快照；有任何代码/配置差异就拒绝复用，请改用新版本号。`--from-version` 则只读取存档，忽略当前工作算法，连官方评分代码也使用存档。它与 `--optimizer`、`--include`、`--design` 互斥；种子、样例、线程仍可调整。Python 环境需按存档 `config.json` 的环境信息准备；脚本记录依赖版本但不会自动安装旧环境。

不指定版本号时，脚本按代码包哈希自动生成 `auto_…`，相同代码会归到同一版本。长期实验建议显式命名。

## 有额外代码或配置时

当前基线只需要 `my_optimizer.py`，必要的官方运行依赖会自动保存。将来新增 `solver/` 或参数文件后，在**首次注册版本**时显式包含它们，例如：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --version v003_search --include solver --include configs/search.json --case-ids 0 --note '保存搜索模块与参数配置'
```

后续复用同名版本时省略 `--include`，脚本会沿用该版本的文件清单。新增依赖路径时需要明确补充 `--include` 并使用新版本号。

所有快照输入应在仓库内。测试实际在 `source/` 根目录执行，导入和相对配置读取均使用快照；不要在 `source/` 写结果，也不要直接编辑里面的算法。`__pycache__`、虚拟环境和 Git 元数据不会复制；单个快照文件限 10 MiB，完整数据和大模型权重不放入代码版本。未来使用外部模型时还需额外管理权重文件及哈希，当前工具不会自动封装它们。

## 结果对应与对比

每次运行的 `config.json` 保存实际命令、Git 提交及未提交状态、源码包哈希、设计说明哈希、所选输入与标签的 SHA256、Python/包版本、机器、种子和线程。即使工作区尚未提交，保存的代码仍对应本次测试；Git 提交号只提供来源，代码快照与指纹才是本次实际内容。

每次运行会复制一份当时的 `DESIGN.md`。以后可以补充版本级 `DESIGN.md` 的结果分析，而不会改变先前运行的设计记录。修改设计草稿也不会自动修改已归档的说明；算法代码则应只在工作文件里改，重新注册新版本。

`INDEX.md` 一行对应一次运行，展示样例、种子、线程、流程是否通过、合法数、成本总分、真实求解耗时合计和对比组。失败测试也保留，缺数据和失败运行不会显示为有效性能成绩。

**仅同一对比组适合直接比较**：组指纹包含样例顺序、种子、线程、所选数据、官方评分代码、测试运行器、环境与机器，不包含算法代码。不同算法因此能在相同条件下比较。仍须人工确认设计里的搜索预算一致；不能仅凭相同对比组就忽略算法预算差异。不同种子的稳定性可以另外综合分析，但不要直接混排单次成本和耗时。

中途失败会保存配置、设计、摘要，并更新索引；强制杀进程或断电可能只留下配置，标为“未完成”。拉取/合并其他机器记录后可重建索引：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --rebuild-index
```

GitHub 上保留设计、源码和轻量结果；完整坐标及日志在测试机器的 `reports/experiments/`，其他机器需要重跑或手动复制原始报告。脚本不自动提交 Git；实验完成后检查实际文件再提交：

```powershell
git status --short
git add experiments
git commit -m 'Archive optimizer design and experiment results'
git push origin project/baseline
```

`--output-dir` 仍可指定完整原始输出的位置，轻量归档照常生成。`--store-root` 可指定另一套归档根目录，通常不需要修改；仓库的 `.gitattributes` 只保证默认 `experiments/versions/**/source/` 快照在 Git 中不改变换行字节。不要同时向同一套实验目录并行写入；服务器上继续顺序运行。
