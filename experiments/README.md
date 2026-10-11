# 算法方案与测试结果

先看 [INDEX.md](INDEX.md)：点击版本读方案，点击运行读结果摘要。每版只有一个算法文件，直接通过 --optimizer 加载；所有结果就地保存在同版本 runs/。

```text
experiments/
├─ README.md / INDEX.md
└─ versions/
   ├─ v000_baseline/                官方 B*-tree + 模拟退火
   ├─ v001_maxrects/                公开 MaxRects 方法的 FloorSet 适配
   └─ v002_groupflow/               分组小岛、连线引导与扫描线合法化
      ├─ DESIGN.md                 原理、来源、参数、观察与局限
      ├─ my_optimizer.py           该版唯一算法代码
      └─ runs/运行名/
         ├─ config.json            条件、命令、环境及代码/数据指纹
         ├─ summary.json           流程、合法性、成本、耗时及失败原因
         ├─ diagnostics.json       硬约束与软约束违反诊断
         ├─ result.json            完整官方评测结果（本地）
         ├─ solutions.json         各模块 (x,y,w,h) 坐标（本地）
         ├─ rescore.json           已保存坐标的重新评分（本地）
         └─ run.log                日志与异常（本地）
```

## 选择版本并测试

从仓库根目录运行：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v002_groupflow/my_optimizer.py --case-ids 0 49 99 --require-feasible
```

- --optimizer 必填，路径必须是 experiments/versions/版本/my_optimizer.py，父目录就是版本名，无需 --version 或 --from-version。
- --case-ids 选择用例，默认 0、49、99；--all 表示全部 100 例，两者互斥。
- 默认保留结果快照；--no-snapshot 仅临时保存输出，结束后清理，已有结果保持不变。
- 默认种子 20261011、2 个计算线程，顺序测试；--note 可写测试目的。
- --require-feasible 要求布局全部合法，失败返回 2；流程错误返回 1，流程通过返回 0。

运行名包含版本、my_optimizer、用例、时间和种子，例如 `v002_groupflow__my_optimizer__cases_0-49-99__20261011_181409_746284_seed20261011`。每次独立建目录，不覆盖旧结果。先看 summary.json，再通过 diagnostics.json 定位约束问题；流程通过不等于布局合法。

## 更新方案

从上一版复制 DESIGN.md 与 my_optimizer.py 到新的版本目录，例如 v003；不要复制 runs/。直接修改新目录中的两个文件，再以同样命令选择新路径。完整命令见 [GUIDE 第 4.4～4.5 节](../GUIDE.md#44-修改后的一键验证与测试)。

第一次保存测试后，代码指纹受保护，继续修改算法必须建立下一版；同版追加测试只改变用例等参数。方案说明可补充观察。官方代码由所有版本共用，不另建 source/、drafts/ 或比赛目录下的算法副本。

config/summary/diagnostics 和版本的两个文件随 GitHub 保存。完整结果、坐标、重评分与日志留在同一 runs 目录的本地文件中，由 Git 忽略。仅同一对比组的成功测试适合直接比较，且搜索预算需一致。历史记录内部的旧路径按当时事实保留，当前文件位置以索引链接为准。

当前新策略的原理、与现有实现的区别及基本测试结果见 [v002_groupflow/DESIGN.md](versions/v002_groupflow/DESIGN.md)。它是本项目的独立组合探索，不作世界首创新颖性声明。

## 最新完整测试

2026-10-11，三版均完成全部 100 个公开验证用例及保存后重评分，使用相同种子、2 个 CPU 线程并顺序执行，对比组相同。

| 版本 | 合法数 | 官方加权总成本 | 求解合计秒数 |
|---|---|---|---|
| v000 官方模板 | 0/100 | 10.000000 | 1576.224 |
| v001 MaxRects | 100/100 | 9.122373 | 115.798 |
| v002 GroupFlow | 100/100 | 3.822786 | 78.670 |

v000 全部因固定尺寸/预放置硬约束被判非法，10 是罚分；见 [v000 完整测试说明](versions/v000_baseline/DESIGN.md#完整公开验证集测试2026-10-11)。成本计算的参考线长/面积来自数据标签，不是 v000 的运行结果，见 [GUIDE 第 5 节](../GUIDE.md#5-测试结果如何阅读与归档)。

v001、v002 都 100/100 合法，后者成本降低 58.1%，每个用例成本都更低，但每个用例包围盒面积都更大。逐项对比和局限见 [v002 完整测试说明](versions/v002_groupflow/DESIGN.md#完整公开验证集测试2026-10-11)，每次运行的原始测量入口见 INDEX。各算法保持原预算，速度是本地单次实测；RuntimeFactor=1，不是正式比赛速度排名。
