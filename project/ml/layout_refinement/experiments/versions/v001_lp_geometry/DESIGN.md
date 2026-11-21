# v001：固定拓扑的传统几何优化

## 目的与边界

实现交接协议 v1 的 `optimize_geometry`，作为外层 RL 的确定性环境执行器。输入只来自官方 `solve` 参数、候选分离拓扑和合法 warm start；不需要模型、训练标签或隐藏参考值。本版本不训练 RL，也不实现 CBL 编解码。CBL 解码器后续可将允许的分离关系交给这个后端；完整 room 拓扑和 room 内包含关系仍须由相应适配器表达和检查，不能将二者默认为等价。

源码在本版本目录内保存；阶段入口 `layout_refinement/geometry.py` 只重导出接口。已有第一阶段版本和九维收益回归模型保持原样。

## 算法

1. 校验输入掩码与 warm start，验证 `separation_dag/v1` 两轴无环，并用传递可达性验证每对模块至少在一轴有分离关系。
2. 固定当前宽高，用 SciPy 1.11.4 的 `linprog(method="highs-ds")` 求模块位置。分离不等式、非负坐标、预放置坐标和固定尺寸作为硬条件。
3. 使用绝对值上界变量精确表达加权模块中心曼哈顿线长；外框面积用 warm start 外框处的一阶线性目标提出候选。边界距离和同组生成树的间隙是线性软目标，不能替代真实违反计数。
4. 对自由模块用 `w=sqrt(A)*exp(z), h=A/w` 提出少量确定性尺寸候选，每个候选重新解位置 LP。兼容的等面积自由 MIB 组共同改变 z；不兼容或含固定模块的组不强制共同变形。固定及预放置宽高不参与尺寸搜索。
5. 对候选重新检查实际几何，按固定的输入代理目标选择最佳；符合候选拓扑的原 warm start 也参与比较。候选拓扑改变后，不得将不满足新拓扑的旧布局作为成功结果。

本版本线长与官方实现一样，计算模块中心之间、固定引脚与模块中心之间的加权曼哈顿距离。尺寸探索只尝试有限候选；`infeasible` 表示所尝试尺寸均未获得可行解，不证明所有尺寸下拓扑不可行。固定尺寸时，LP 目标可全局求解；含面积、离散软违反及 z 搜索的整体过程没有全局最优保证。

## 固定代理目标

令 `S=sqrt(sum(area_targets))`，`Wref=S*sum(connection_weights)`（无连接时取 S），`Aref=sum(area_targets)`。一次调用中这些尺度固定，不依赖候选：

```text
J = (1 + 0.5*(wire/Wref + bbox_area/Aref)) * exp(2*violations_relative)
```

`objective_id` 绑定本版本目标和容差配置。它是只用输入的搜索代理，不是带隐藏参考值的官方成本。LP 中的间隙和面积线性化仅用于生成候选；接收、报告和外层奖励使用上述 J 与真实软违反率。

软约束返回 Boundary、Grouping、MIB 三项计数、总计数、最大可能计数和违反率。Boundary 用实际模块外框，容差 `1e-6`；MIB 使用 Python `round(value, 4)`；Grouping 按正长度边接触连通，点接触不算。该计数器用 NumPy 实现，测试用 Shapely 的矩形并集独立核对 Grouping。

## 时间、数值与回退

总预算采用 `time.perf_counter`；LP 的原生 `time_limit` 每次只拿剩余预算。固定最多两 CPU 线程，不读环境变量来改变算法。函数计时包含 warm start 复制、校验、组图构造、求解及打分；调用方另将 `ProblemInput.from_solve` 适配和首次导入耗时计入第二阶段总预算。零预算返回 `timeout` 且 `layout=None`；超时、非法拓扑和没有可行候选不携带候选矩形，调用方保留原状态。

本组件依赖清单单独固定 NumPy 1.23.5 与 SciPy 1.11.4。核对源码确认 SciPy 1.8 和 1.10 会丢弃未知 `threads` 选项，因此本入口明确要求 SciPy >=1.11.4，防止声称限制线程而实际未传入。测试同时在原生 HiGHS 调用边界验证线程参数和剩余时间确实传递。验证使用项目内独立虚拟环境，不改第一阶段的环境清单。

调用不修改输入。输出恢复预放置四元组及固定尺寸，重新检查非负、有限值、正尺寸、重叠、面积、固定几何和候选拓扑；不直接接受求解器中间解。浮点求解可能使软接触存在微小间隙，最终统计仍使用实际几何，不能扩大软约束容差掩盖该情况。

## 验证与复现

本版本先使用合成问题验证解析最优线长、锚点冲突、拓扑覆盖、硬约束、真实软违反、尺寸搜索、超时、输入只读和可重复性。真实公开样例仅在算法及预算冻结后，用仓库统一 `project/scripts/test_optimizer.py` 集成验收；本组件本身不是官方 `MyOptimizer` 提交入口。

```powershell
& .\project\.venv\Scripts\python.exe -B -m unittest project.tests.test_rl_geometry -v
```

## 来源

- [SciPy 1.11.4 HiGHS LP 接口](https://docs.scipy.org/doc/scipy-1.11.4/reference/optimize.linprog-highs.html)：稀疏线性规划、状态和原生时间限制；[该版本源码](https://github.com/scipy/scipy/blob/v1.11.4/scipy/optimize/_linprog_highs.py)将未知选项透传原生求解器。
- 本仓库 `iccad2026contest/iccad2026_evaluate.py`：硬检查与三类软约束的统计口径，官方源码不修改。
- 第一阶段 v020 的 NumPy 接触图与输入可得质量统计提供实现参照；本版本独立实现，不导入其模型、归档后处理器或参考代理参数。

## 本次验证结果

Python 3.10.11、NumPy 1.23.5、SciPy 1.11.4、Shapely 2.1.2，Windows CPU；30 项合成测试全部通过，无跳过。额外的合成网格检查使用固定种子 20261122、每例五秒上限和默认八次尺寸候选，未读取官方数据或模型。

| 合成模块数 | 硬合法 | 输入代理成本 → 输出代理成本 | 函数耗时（秒） |
|---|---|---|---:|
| 21 | 是 | 48.999339 → 3.683514 | 0.066894 |
| 70 | 是 | 46.225546 → 6.703390 | 0.322282 |
| 120 | 是 | 46.237948 → 6.737697 | 0.786755 |

这些成本只用于本组件的合成验证，不能当作官方分数或真实布局质量结论。计时从 `optimize_geometry` 入口开始；首次导入及调用方输入适配不包含在表内，完整两阶段 `solve` 计时仍待集成。

验证命令：

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v001_lp_geometry.validate --output project/ml/layout_refinement/experiments/versions/v001_lp_geometry/VALIDATION.json
```

`VALIDATION.json` 保存实际指标、环境、配置及本版本源码/公共入口/依赖/测试的 SHA-256。已有记录不覆盖；后续运行改用 `runs/<新运行>/validation.json`。该版本已留下验证记录，算法调整须建立后续版本；官方输入、归档第一阶段源码及权重均未修改。
