# 官方计时与分数

当前推荐v020：**Alpha官方历史逐例时间参考0.7392665002，本地R=1分1.0425415649**。这是固定历史时间参考估计，不是组织方榜单或隐藏Beta结果。0.7尚未达到。

## 原官方公式

每例：

```text
h = max(0, HPWL / HPWL_ref - 1)
a = max(0, bbox_area / area_ref - 1)
Q = 1 + 0.5*(h+a)
Vrel = (Boundary + Grouping + MIB violations) / Nsoft
P = exp(2*Vrel)
R = actual_solve_seconds / case_median_seconds
T = max(0.7, max(0.01,R)^0.3)
C = min(Q*P*T, 9.999999)  if hard feasible, else 10
total = sum(exp(N/12)*C) / sum(exp(N/12))
```

官方本地评测将R强制设为1；本地理论下限1.0。跨提交计时公式的理论下限0.7，不证明所有任务均可达到。Nsoft为有边界要求的模块数，加各Grouping和MIB组的成员数减一。Boundary按违反的模块计，Grouping按矩形并集连通分量减一，MIB按四位小数宽高的不同形状数减一；点接触不能连接组。

硬检查包括无重叠、自由模块面积1%容差、固定尺寸和预放置保持；额外按官方Q19检查非负。官方源码保持原样。

## 当前各项

| 项目 | v020 |
|---|---:|
| 加权线长正差h | 1.594673% |
| 加权外框面积正差a | 1.158777% |
| 加权Q | 1.01376725 |
| 加权Vrel | 1.324117% |
| 加权P | 1.02823709 |
| Boundary / Grouping / MIB总数 | 32 / 16 / 0 |
| 加权R | 0.21589604 |
| 加权T | 0.70840773 |
| T=0.7例数 | 89/100 |
| 官方本地R=1 | 1.04254156 |
| Alpha历史时间参考 | **0.73926650** |

因子均值不能相乘；必须逐例相乘、截断再加权。违反总数未加权。100例全部硬合法、非负、保存坐标后官方重评分一致。相对v008，98例本地成本改善、2例持平（1e-7容差）。

## 计时边界与实际资源

官方Q14/Q28将库/模型初始化与权重加载排除在solve外；输入编码、推理、传输、连续搜索、全部锥程序、QP、候选比较、精修和输出检查均计入完整solve。没有后台漏计工作。

v020完整solve合计95.564182秒，均值0.955642、中位数0.764419、P95=2.517094、最慢4.149627。新进程构造7.628915秒，含固定合成签名JIT；PROFILE.json基于内部样例同步测量，不能替代正式时间或用于选最快公开重跑。单张A10080GB PCIe，CPU最多2路候选搜索，PyTorch2线程、BLAS1线程。

精确QP最多4次，每次80迭代及0.5秒原生安全限，旧budget参数只作诊断；联合形状追加软预算0.006*N秒，构造可能小幅超限，全部实际耗时进入评分。高精度精修不接收墙钟截止的中间解，但联合搜索仍有软时限，未保证整体逐位可复现。

## 来源与重算

[官方Alpha时间来源](official/README.md)的100行test_id=0..99与公开config21..120逐例匹配，CSV哈希804c3432febb88a8f8ee0a8c0ede4b4598a5cf3c109d68de6a6ca86f05d211bd；时间合计464.078秒。分母是逐例中位数，不能使用总时间比值或隐藏Beta时间。

```bash
"$PYTHON" -B project/scripts/score_report.py \
  --summary project/ml/initial_placement/experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json \
  --output project/ml/initial_placement/experiments/benchmarks/score-verification-v020
```

输入摘要旁需有服务器保存的diagnostics.json和solutions.json。脚本调用原官方compute_cost和compute_total_score；已有输出不覆盖。

## 剩余差距与历史回退

当前只算Q为1.01376725，加入软罚到1.04254156，再加入实际时间到0.73926650。保持布局而令全部T触底，只能到0.72977910；再移除软违反则为0.70963708。0.7还需要消除线长/面积正超额；纯速度优化不足。

| 版本 | 本地R=1 | Alpha参考 | solve秒 |
|---|---:|---:|---:|
| v005 | 1.099050 | 0.779486 | 58.22 |
| v008 | 1.067816 | 0.749228 | 54.02 |
| v012，回退 | 1.070875 | 0.767043 | 116.39 |
| v020，当前 | **1.042542** | **0.739267** | 95.56 |

v012相对自身本次初始结果均不退化，但旧限时QP独立运行的初值有差异；不能把局部保护扩展为跨次保证。v020代理取舍也有估计风险；实际无退化不等于普遍证明。所有公开比较有长期选择偏差，不代表隐藏集结果。

## 文件介绍

- [score_report.py](../scripts/score_report.py)：时间表指纹、映射、非负及逐项重算。
- [test_optimizer.py](../scripts/test_optimizer.py)：原官方完整solve、硬检查、保存坐标重评分。
- [profile_optimizer.py](../scripts/profile_optimizer.py)：内部同步阶段与构造审计。
- [score_breakdown.json](../ml/initial_placement/experiments/versions/v020_refined_reference/alpha_reference/score_breakdown.json)：全部公式项与贡献。
- [per_case.csv](../ml/initial_placement/experiments/versions/v020_refined_reference/alpha_reference/per_case.csv)：100例绝对值、参考值、R/T、权重和分数。
- [QUALITY_AUDIT.json](../ml/initial_placement/experiments/versions/v020_refined_reference/QUALITY_AUDIT.json)：原生成/QP/最终/旧版逐例成本及代理风险接收。
- [PROFILE.json](../ml/initial_placement/experiments/versions/v020_refined_reference/PROFILE.json)：内部样例初始化/阶段计时。
- [QUALITY_RESEARCH.md](QUALITY_RESEARCH.md)：内部研究、失败、选择依据与局限。
