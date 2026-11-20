# 传统实验目录

## 文件介绍

| 文件 | 用途 |
|---|---|
| [INDEX.md](INDEX.md) | 按版本与运行列出用例数、可行率、成本、用时和摘要入口 |
| `versions/<版本>/DESIGN.md` | 说明该版本的摆放规则、约束处理和已知局限 |
| `versions/<版本>/my_optimizer.py` | 该版本的可执行求解器 |
| `versions/<版本>/runs/<运行名>/config.json` | 运行参数、数据和代码指纹 |
| `versions/<版本>/runs/<运行名>/summary.json` | 流程状态及逐例可行性、成本和耗时 |
| `versions/<版本>/runs/<运行名>/diagnostics.json` | 逐例的线长、面积和约束违反诊断 |

算法说明和运行命令见[传统方法](../README.md)。查看参数、诊断文件和版本归档规则请读[共用指南](../../GUIDE.md)。
