# 算法方案与测试结果

每个版本只保留三项：`DESIGN.md`、`my_optimizer.py` 和 `runs/`。先看 [INDEX.md](INDEX.md)，点击版本查看方案，点击运行查看测试摘要。

```text
experiments/
├─ README.md / INDEX.md
└─ versions/v000_baseline/
   ├─ DESIGN.md                  该版唯一的方案说明
   ├─ my_optimizer.py            该版唯一的算法代码
   └─ runs/运行名/
      ├─ config.json             用例、种子、线程、环境和文件指纹
      ├─ summary.json            流程、合法性、成本、耗时与失败原因
      ├─ diagnostics.json        重叠、面积、固定/预放置等约束违反
      ├─ result.json             完整官方评测结果
      ├─ solutions.json          各模块 (x,y,w,h) 坐标
      ├─ rescore.json            已保存坐标的重新评分
      └─ run.log                 终端日志与异常
```

算法之外的官方程序由所有版本共用仓库原文件。每个版本不复制官方程序，不保留 `source/`、`drafts/`、`manifest.json`，每次测试不重复保存方案说明。

## 建立与修改一版方案

以下以尚不存在的 `v001` 为例，从仓库根目录复制上一版的两个文件：

```powershell
New-Item -ItemType Directory -Path experiments/versions/v001 | Out-Null
Copy-Item experiments/versions/v000_baseline/my_optimizer.py experiments/versions/v001/my_optimizer.py
Copy-Item experiments/versions/v000_baseline/DESIGN.md experiments/versions/v001/DESIGN.md
```

直接修改新目录的 `my_optimizer.py`，在 `DESIGN.md` 写清目标、算法与参数、相对上一版的变化、测试观察及局限，然后运行：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v001/my_optimizer.py --version v001 --case-ids 0 --snapshot
```

默认保留快照，`--snapshot` 可以省略。结果直接保存在 `experiments/versions/v001/runs/`。

同一版本增加测试时，保持算法不变，继续运行：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --from-version v001 --case-ids 0 49 99
```

第一次测试后，算法指纹记入 `config.json`。如果之后改变该版本代码，脚本会拒绝继续测试；请建立 `v002` 并保留 `v001`。方案说明可以补充观察，每次配置记录其指纹，不再保存说明副本。

也支持从 `iccad2026contest/my_optimizer1.py` 等已有工作文件注册新版本；脚本保存为版本目录的 `my_optimizer.py`，自动生成可填写的 `DESIGN.md`。原始算法文件名保留在配置和运行名中。省略 `--version` 时按算法哈希自动命名为 `auto_…`。

## 参数和结果查找

- `--optimizer 路径`：选择算法文件，默认 `iccad2026contest/my_optimizer.py`。
- `--case-ids 0 49` 或 `--all`：选择用例，默认 `0、49、99`。
- `--snapshot` / `--no-snapshot`：保留 / 不保留快照，默认保留；关闭时仍执行全部检查，结束后清理临时文件。
- `--version 名称`：为方案指定版本，支持小写英文、数字、下划线和连字符。
- `--from-version 名称`：直接测试已保存的算法，仍共用当前仓库官方程序。

运行名包含算法名、用例、时间和种子，例如 `my_optimizer1__cases_0-49__20261011_171500_123456_seed20261011`；`0-49` 表示两个所选 ID，全量测试记为 `all100`。每次运行使用新目录，旧结果不覆盖。

从 `summary.json` 看流程与合法性，再看 `diagnostics.json` 找约束问题。流程通过不代表布局合法。仅同一对比组的成功运行适合直接比较，组指纹包含用例顺序、种子、线程、数据、共享官方程序、测试脚本和环境/机器；搜索预算仍需一致。

配置、摘要、诊断和版本的两个文件可随 GitHub 保存。完整结果、坐标、重评分和日志保存在同一运行目录，由 Git 忽略；测试脚本不自动提交或上传。

迁移保留了基线两次测试的原始 JSON 与日志，其内部旧路径字段是当时的历史信息；当前文件位置以本目录结构和索引链接为准。旧目录的方案副本和草稿内容相同，已合并为版本级说明。
