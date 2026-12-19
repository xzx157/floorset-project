# The FloorSet Challenge 课程项目报告

本报告面向 VLSI CAD 课程。中英文两版均采用 ACM 会议双栏模板，保留中文署名。首页给出[源代码仓库](https://github.com/xzx157/floorset-project)、默认分支 `main` 和[固定的求解器快照](https://github.com/xzx157/floorset-project/tree/992a37b781728974d245b9457718aaacd8de6a82/project)。成员分工按仓库中可追踪的工作归纳。

## 文件介绍

### 中文版

| 文件 | 内容 |
|---|---|
| [output/pdf/FloorSet-zh.pdf](output/pdf/FloorSet-zh.pdf) | 中文课程报告，含团队分工、实现过程、三组实验和改进建议 |
| `output/FloorSet-zh-LaTeX.zip` | 可直接上传 Overleaf 的中文源码包，已包含参考文献库 |
| [zh/main.tex](zh/main.tex) | 中文编译入口，含项目目标、赛题要求、计分示例、训练及求解过程 |
| [zh/evaluation.tex](zh/evaluation.tex) | 实验设计、结果解读、总结和复现入口 |
| [zh/pipeline.tex](zh/pipeline.tex) | 布局求解流程图 |
| [zh/exchange.tex](zh/exchange.tex) | 第 57 题模块交换前后的局部图 |
| [zh/timing.tex](zh/timing.tex) | 五个规模区间的阶段耗时与计分权重 |
| [zh/main-table.tex](zh/main-table.tex) | 官方公开验证集的三种配置对照 |
| [zh/paired-table.tex](zh/paired-table.tex) | 从合法化到同一父布局配对回放的结果 |
| [references.bib](references.bib) | 两版共用的英文原始文献条目 |

### 英文版与共用资料

| 文件 | 内容 |
|---|---|
| [output/pdf/FloorSet.pdf](output/pdf/FloorSet.pdf) | 双栏报告，包含源代码链接、实验图表与参考资料 |
| [.gitignore](.gitignore) | 忽略 LaTeX 编译缓存和本地预览 |
| `output/FloorSet-LaTeX.zip` | 本地打包的 LaTeX 源码，包含所有编译所需的 tex 和 bib 文件 |
| [main.tex](main.tex) | 课程任务、团队工作、计分规则与实现过程，文档编译入口 |
| [outcome.tex](outcome.tex) | 首页的最终验收结果 |
| [pipeline.tex](pipeline.tex) | 从输入图到输出矩形的示意图 |
| [evaluation.tex](evaluation.tex) | 测试设计、结果、案例、课程总结和复现入口 |
| [exchange.tex](exchange.tex) | 诊断第一轮第 57 题的同尺度局部图，平移与裁剪后保留三位小数 |
| [figures.py](figures.py) | 从实测摘要生成结果表、配对表和分规模耗时图 |
| [main-table.tex](main-table.tex) | 独立完整运行的三轮得分、无违反数量与实际用时 |
| [paired-table.tex](paired-table.tex) | 合法化、精修、基础搜索与两种动作排序的逐阶段结果 |
| [timing.tex](timing.tex) | 各规模的阶段耗时和评分权重 |
| [references.bib](references.bib) | 参考资料，编译只列正文引用项 |
| [WRITING_PLAN.md](WRITING_PLAN.md) | 前期资料清单与写作计划，原有实测值属于早期批次 |
| [../model_test/report_a100/README.md](../model_test/report_a100/README.md) | 本次独立实验设计、原始证据索引和复算说明 |

## 复现与编译

从仓库根目录运行以下两条命令，先从逐题 CSV 核对统计，再生成两个数据表与耗时图。原有的 12 月 16 日发布数据只作历史参照。课程报告主表使用 12 月 20 日的独立复测。开发阶段的 GroupFlow 起点来自[原始独立测试摘要](../traditional/experiments/versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/summary.json)，只作项目进展背景。

```sh
python project/model_test/report_a100/summarize.py
python project/report/figures.py
```

英文版在 `project/report/` 下编译，中文版在 `project/report/zh/` 下编译。两版均使用 TeX Live 的 ACM 模板、TikZ 和 Fandol 中文字体，中文版还使用 xeCJK。中文版与英文版共用同一批实测结果，图表标签分别维护。上面的图表生成脚本只更新英文版。

编译已有源码不需要训练数据、Python 或 GPU。使用 Overleaf 时上传对应版本的源码压缩包，选择 XeLaTeX，入口为 `main.tex`。本地中文源码默认读取上一级的 `references.bib`，独立压缩包从同目录读取该文件。

```sh
xelatex -halt-on-error main.tex
bibtex main
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

编译输出为 `main.pdf`。两版的提交文件分别为 `output/pdf/FloorSet.pdf` 和 `output/pdf/FloorSet-zh.pdf`。页数包含图表和参考资料。课堂展示幻灯片属于独立交付物。
