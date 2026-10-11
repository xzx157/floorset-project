# 实验版本与测试索引

每个版本只保留 DESIGN.md、my_optimizer.py 和 runs/；每行对应一次测试。
点击版本查看方案，点击运行查看 summary.json；同一对比组的成功运行可直接比较。

| 版本 / 设计 | 运行 / 结果 | 样例 | 种子 | 线程 | 流程 | 合法数 | 成本总分 | 求解秒数合计 | 对比组 |
|---|---|---|---|---|---|---|---|---|---|
| [v000_baseline](versions/v000_baseline/DESIGN.md) | [20261011_165201_622346_seed20261011](versions/v000_baseline/runs/20261011_165201_622346_seed20261011/summary.json) | 0 | 20261011 | 2 | 通过 | 0/1 | 10.000000 | 1.390 | 3b343c2303be |
| [v000_baseline](versions/v000_baseline/DESIGN.md) | [20261011_165218_073161_seed20261011](versions/v000_baseline/runs/20261011_165218_073161_seed20261011/summary.json) | 0,49,99 | 20261011 | 2 | 通过 | 0/3 | 10.000000 | 104.151 | ae9340e4bc50 |
| [v000_baseline](versions/v000_baseline/DESIGN.md) | [my_optimizer__cases_0__20261011_173156_368882_seed20261011](versions/v000_baseline/runs/my_optimizer__cases_0__20261011_173156_368882_seed20261011/summary.json) | 0 | 20261011 | 2 | 通过 | 0/1 | 10.000000 | 1.363 | 090f8bc10c14 |
| [v000_baseline](versions/v000_baseline/DESIGN.md) | [v000_baseline__my_optimizer__cases_0__20261011_174953_333162_seed20261011](versions/v000_baseline/runs/v000_baseline__my_optimizer__cases_0__20261011_174953_333162_seed20261011/summary.json) | 0 | 20261011 | 2 | 通过 | 0/1 | 10.000000 | 1.370 | 3b1449c5b5be |
| [v000_baseline](versions/v000_baseline/DESIGN.md) | [v000_baseline__my_optimizer__cases_all100__20261011_195647_976899_seed20261011](versions/v000_baseline/runs/v000_baseline__my_optimizer__cases_all100__20261011_195647_976899_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 0/100 | 10.000000 | 1576.224 | 2b08d20aab6b |
| [v001_maxrects](versions/v001_maxrects/DESIGN.md) | [v001_maxrects__my_optimizer__cases_0-49-99__20261011_174710_474157_seed20261011](versions/v001_maxrects/runs/v001_maxrects__my_optimizer__cases_0-49-99__20261011_174710_474157_seed20261011/summary.json) | 0,49,99 | 20261011 | 2 | 通过 | 3/3 | 8.515451 | 6.350 | ee7f0938e26d |
| [v001_maxrects](versions/v001_maxrects/DESIGN.md) | [v001_maxrects__my_optimizer__cases_0__20261011_174958_133274_seed20261011](versions/v001_maxrects/runs/v001_maxrects__my_optimizer__cases_0__20261011_174958_133274_seed20261011/summary.json) | 0 | 20261011 | 2 | 通过 | 1/1 | 4.289362 | 0.033 | 3b1449c5b5be |
| [v001_maxrects](versions/v001_maxrects/DESIGN.md) | [v001_maxrects__my_optimizer__cases_all100__20261011_183951_619633_seed20261011](versions/v001_maxrects/runs/v001_maxrects__my_optimizer__cases_all100__20261011_183951_619633_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 9.122373 | 115.798 | 2b08d20aab6b |
| [v002_groupflow](versions/v002_groupflow/DESIGN.md) | [v002_groupflow__my_optimizer__cases_0-49-99__20261011_181409_746284_seed20261011](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_0-49-99__20261011_181409_746284_seed20261011/summary.json) | 0,49,99 | 20261011 | 2 | 通过 | 3/3 | 4.884784 | 3.662 | ee7f0938e26d |
| [v002_groupflow](versions/v002_groupflow/DESIGN.md) | [v002_groupflow__my_optimizer__cases_all100__20261011_184206_095828_seed20261011](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261011_184206_095828_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 3.822786 | 78.670 | 2b08d20aab6b |
