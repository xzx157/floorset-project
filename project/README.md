# Transformer约束芯片布局

基于Intel FloorSet与ICCAD2026 Problem C，输入面积、连线、引脚和放置约束，输出原编号矩形布局。第一阶段结合关系Transformer、连续优化、锥合法化、高精度QP和共享形状搜索；第二阶段的PPO/ECBL研究及v032集成入口独立保留，当前推荐第一阶段入口为 v057，权重沿用 v020。

当前推荐 **v057_preserved_refinement**，入口和权重位置见 [SELECTED.json](ml/initial_placement/SELECTED.json)。同一 A100 三轮完整公开100题中，solve 总时间均值 **76.580 → 72.093 秒（降低5.86%）**；Alpha×0.261023 的主时间情景 Cost **0.898011 → 0.887630（降低1.16%）**。未含时间的布局 Cost **1.031610 → 1.031867（增加0.0249%）**，符合采用标准「布局均值增幅≤0.05%，总体含时 Cost 必须降低」。五种时间情景的均值均降低，600次全部硬合法并重评分一致；不代表隐藏集成绩或逐题保证。[完整结果与采用条件](model_test/acceleration/a100/speed_20261203_221227/RESULTS.md) · [估算分母来源](model_test/timing_reference/README.md)

冻结训练/checkpoint 基线 **v020_refined_reference**：公开100例全部硬合法、非负且坐标重评分一致，官方本地R=1分 **1.042542**，官方Alpha历史逐例时间参考 **0.739267**，完整solve合计95.56秒。参考分不是组织方榜单，0.7尚未达到。验证数据不参与神经训练或代理拟合；长期公开选择偏差与代理风险在说明中披露。

先读[最终设计与结果](docs/FINAL_REPORT.md)，再按[运行指南](GUIDE.md)复现；代码入口见[第一阶段文件说明](ml/initial_placement/README.md)。Git只保留核心代码、复现入口、维护测试及必要测评证据；原始数据、权重和完整正式输出留在服务器课程目录。克隆后请从[最终checkpoint Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)下载匹配权重，按[安装说明](ml/initial_placement/experiments/versions/v020_refined_reference/CHECKPOINT.md)校验并放置。

## 后续实验

早期 GroupFlow 集成版本及未采用的 RL 消融已归档。对应的源码、测试和结果可从清理前的版本查阅。[历史实验说明](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/README.md)

后续的含时间项公开验证使用 **v048_exact_geometry**。在冻结 v020 合法化后，用短时形状精修、精确 HPWL 和轴向滑动平衡质量与耗时。公开百题同机复跑的 Alpha 历史中位数参考分从 v045 的 **0.730815** 降到 **0.720274**，完整 solve 合计 **94.008 秒**，100 题全部硬合法。[设计与含时对照](ml/initial_placement/experiments/versions/v048_exact_geometry/RESULTS.md)

**v049_timed_contact_repair** 限制位置 QP 并按需执行形状搜索。公开百题逐题复用同一合法化结果时，含时 Cost 从 **0.825432** 降到 **0.808525**，几何实耗从 61.716 秒降到 43.126 秒，两版均 100/100 硬合法。[含时对照和复现](ml/initial_placement/experiments/versions/v049_timed_contact_repair/RESULTS.md)

**v050_ecbl_slot_search** 在 v049 终局尝试一次受保护的 ECBL 房间交换。**v051_residual_cone** 进一步验证残余约束触发的锥规划。[v050 公开百题对照](ml/initial_placement/experiments/versions/v050_ecbl_slot_search/RESULTS.md) · [v051 验证结果](ml/initial_placement/experiments/versions/v051_residual_cone/RESULTS.md)

第二阶段后续设计和有限样例结果见[最终说明的研究状态](docs/FINAL_REPORT.md#第二阶段的后续研究状态)；其新增协作代码和证据保留。

v016/v033 完成等实际 LP 工作量对照与计划 LP 数条件监督。12 题双种子中，无 Actor 拓扑搜索比固定拓扑 Cost 降低 4.541%，加入当前 Actor 后反而上升 0.405%，尚无额外收益证据。新增 480 个训练前缀、240 个独立验证前缀及初值限额/后续预算调度；预算预测尚未改善排序，v033 保留为实验入口，PPO 仍沿用 v010 权重。[对照、模型和局限](ml/layout_refinement/experiments/versions/v016_work_control/RESULTS.md)

新增 reference-only 图 PPO 开发入口：从目标参考布局的合法扰动训练，Actor 由纯 reference v004 权重迁移，不使用 GroupFlow 初值、缓存或后置质量树。三更新预训练的 P0B 中 Actor 比无 Actor 回退 0.348%，当前检查点不继续扩训；P0 已定位到入围覆盖问题。[设计](ml/layout_refinement/experiments/versions/v020_reference_graph_ppo/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v020_reference_graph_ppo/RESULTS.md)

v022 将 Actor 观测扩为 45 维并改用同图 raw 边际奖励。12 次更新中 24 个训练图仅 1 个非零奖励，P0D 新旧 Actor 搜索图 0/18 改变、成本完全相同，说明当前终局目标仍过于稀疏；保留为未采用实验。[设计](ml/layout_refinement/experiments/versions/v022_structural_actor_ppo/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v022_structural_actor_ppo/RESULTS.md)

v023 用真实 post-sizing 候选成本训练 pairwise/listwise Actor。pairwise 在 P0E 相对 raw 为 3 胜 / 15 平 / 0 负，但收益仅来自一道 40 模块题，加权改善约 0.0067%；listwise 在大规模题回退，PPO 微调无变化。pairwise 保留为研究候选，不替换 raw。[设计](ml/layout_refinement/experiments/versions/v023_rank_supervised_actor_ppo/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v023_rank_supervised_actor_ppo/RESULTS.md)

v024 把监督单位扩展为同题跨菜单候选，离线加权 top-1 regret 降到 0.005903、pairwise accuracy 约 79%；但 P0F 的独立跨菜单名额退化为 raw，混合名额退化为局部 pairwise，说明现有标签只覆盖每题两个菜单，尚不能泛化到完整搜索缓存。[设计](ml/layout_refinement/experiments/versions/v024_cross_menu_ranker/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v024_cross_menu_ranker/RESULTS.md)

v028 固定同一 raw 搜索图，对每题 32 个混合候选做实际精评，直接测量 raw 前六是否漏检。18 个配对中 2 个存在额外收益，均来自 60 模块题第 49 位的 raw 候选；现有 Actor 没有识别该候选，sampled oracle 加权 Cost 为 1.823868，而 raw 和 Actor 均为 1.824128。[设计](ml/layout_refinement/experiments/versions/v028_cache_oracle/DESIGN.md) · [P0I 结果](ml/layout_refinement/experiments/versions/v028_cache_oracle/RESULTS.md)

v029 采集完整 raw 缓存的分位尾部标签，并试验硬负样本 pairwise、显式全缓存 raw 排名、双尾部门额和校准门控。原验证采样中显式恢复模型取得 3 胜 / 15 平 / 0 负，加权 Cost 降低 0.0780%；但换采样种子和新 36 配对均不能复现稳定收益，双尾部门额会丢失 raw 第六名。因此尾部恢复保留为研究入口，不替换 raw。[设计](ml/layout_refinement/experiments/versions/v029_tail_supervision/DESIGN.md) · [P0J 结果](ml/layout_refinement/experiments/versions/v029_tail_supervision/RESULTS.md)

v030 补做每例实际 28 LP 的随机拓扑搜索与纯尺寸优化对照。当前 raw 优先拓扑搜索加权 Cost 为 1.824128；随机拓扑为 2.010483（+10.216%），纯尺寸为 2.214215（+21.385%），reference Actor 控制为 1.874103（+2.740%）。因此当前搜索收益主要来自 raw 代理优先的拓扑路径，而不是拓扑变化或额外尺寸优化本身。[设计](ml/layout_refinement/experiments/versions/v030_control_baselines/DESIGN.md) · [P0K 结果](ml/layout_refinement/experiments/versions/v030_control_baselines/RESULTS.md)

v032 参考 GoodFloorplan 类局部搜索和 Generalizable CBL floorplanner，加入 full-cache raw 排名、Actor 分数、搜索上下文与交互特征训练神经候选排序器。离线 top-6 recall 从45.83%升到58.33%；原验证采样两个神经名额取得 6胜 / 9平 / 3负并把加权 Cost 降到1.819160，但新36配对仍有3次回退。保留为候选恢复研究入口，不替换 raw。[设计](ml/layout_refinement/experiments/versions/v032_context_ranker/DESIGN.md) · [论文映射](ml/layout_refinement/experiments/versions/v032_context_ranker/REFERENCE_NOTES.md) · [P0M 结果](ml/layout_refinement/experiments/versions/v032_context_ranker/RESULTS.md)

v033 完成连续局部搜索轨迹和 replay candidate-Q。初版12条轨迹/48个转移验证了链路；扩展版加入每题3个参考扰动和16候选菜单，合并后训练120个转移、验证72个转移，Q 平均即时奖励从行为策略2.834提升到3.795，接近但仍低于oracle5.819。P0N 中 Q 最终名额和受限Q均为0胜/18平/0负，Q接管孩子/frontier后仍有9次回退。受限Q保持raw安全边界但没有增益，replay-Q保留为研究入口。[设计](ml/layout_refinement/experiments/versions/v033_replay_q/DESIGN.md) · [P0N 结果](ml/layout_refinement/experiments/versions/v033_replay_q/RESULTS.md)

v034 在24个GroupFlow初值上与旧实验同集同种子比较。GroupFlow加权Cost完整复现为5.082787；固定拓扑28 LP为4.812173，raw拓扑搜索28 LP为4.609808，受限Q为4.609812。当前拓扑搜索相对GroupFlow降低9.306%，23胜1负且24/24硬合法，确认低成本参考扰动结果并不是评分口径问题。[设计](ml/layout_refinement/experiments/versions/v034_groupflow_scale/DESIGN.md) · [P0O 结果](ml/layout_refinement/experiments/versions/v034_groupflow_scale/RESULTS.md)

v039 重新探索 RL 在布局改进中的作用：加入全局 ECBL swap/relocate、关系动作特征、Monte-Carlo future-raw Q 与真实 post-sizing Q，并让 stock raw beam 保持不变、RL 只新增探索和入围名额。三轮独立内部验证共36例、每例40 LP；`stock + global/Q` 为3胜/30平/3负，加权Cost 1.347888→1.347497、普通均值1.512986→1.510709，但使用768而非512 fast score，收益集中且不安全。未替换默认入口，保留为后续 GNN/HyperGCN、多步 replay-Q 和 GA 研究的入口。[设计](ml/layout_refinement/experiments/versions/v039_relational_lookahead/DESIGN.md) · [论文映射](ml/layout_refinement/experiments/versions/v039_relational_lookahead/REFERENCE_NOTES.md) · [P0T 结果](ml/layout_refinement/experiments/versions/v039_relational_lookahead/RESULTS.md)

v040 按该方向实现完整实验链路：block/net/Grouping/MIB 超图、两层 HyperGCN、ECBL GA crossover/mutation/aging、多步 clipped PPO 局部精修，并以独立 archive 注入 GA。两套独立内部验证共12例，GA+RL 相对 GA raw 为3胜/9平/0负，说明 RL 局部精修已有可归因增量；但 GA+RL 相对 stock raw 仍为4胜/5平/3负，整体未达采用门槛。[设计](ml/layout_refinement/experiments/versions/v040_hypergraph_ga_rl/DESIGN.md) · [论文映射](ml/layout_refinement/experiments/versions/v040_hypergraph_ga_rl/REFERENCE_NOTES.md) · [P0U 结果](ml/layout_refinement/experiments/versions/v040_hypergraph_ga_rl/RESULTS.md)

v041 将 ECBL crossover 升级为完整 `(block,L,T)` record 重组并修复 permutation，同时从v040策略扩展到12个内部训练题、96条episode、6步PPO。semantic crossover使GA raw加权Cost从2.246332降到2.229101，约0.77%；但扩训策略只取得1胜/11平，低于父策略2胜/10平。因此保留semantic crossover，不采用扩训权重；GA+RL整体仍未超过stock raw。[设计](ml/layout_refinement/experiments/versions/v041_semantic_ga_ppo/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v041_semantic_ga_ppo/RESULTS.md)

v042 进一步把RL动作改为论文式二元accept/reject，并把真实4-LP sizing后成本作为GA-child episode终局奖励。训练得到5正/11零/8负的真实奖励，但P0V阈值0.5和0均与GA raw六题全平，没有产生新的最终赢家；该版保留为动作/奖励对齐基线，不替换默认入口。[设计](ml/layout_refinement/experiments/versions/v042_sizing_aware_accept_reject/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v042_sizing_aware_accept_reject/RESULTS.md) · [论文差异](ml/layout_refinement/experiments/versions/v042_sizing_aware_accept_reject/REFERENCE_NOTES.md)

v043 在完整合法布局精修上补齐 CBL 状态和全动作集 attention：block 级顺序/方向/覆盖/墙/虚假房间特征、受影响端点特征、归一化 query-key 打分、真实4-LP sizing 终止奖励以及 GA child 注入。训练得到6正/16零/2负；P0W 的 GA+RL 为1胜/4平/1负，但 matched GA 仍更好，因此保留为研究实现，不替换默认入口。[设计](ml/layout_refinement/experiments/versions/v043_action_attention_refinement/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v043_action_attention_refinement/RESULTS.md) · [论文差异](ml/layout_refinement/experiments/versions/v043_action_attention_refinement/REFERENCE_NOTES.md)

v044 把真实 sizing 监督推进到 finalist：24个内部训练题采集624条原始标签，按 raw 前12训练288行；冻结 HyperGCN/CBL backbone，训练 residual sizing correction head，并在保留3个 raw 安全槽后从尚未入选候选中补3个。训练 top-1/top-3 为0.667/0.75，但 P0X 相对 action-only RL 六题全平，matched GA 仍更好，因此不替换默认入口。[设计](ml/layout_refinement/experiments/versions/v044_finalist_selector/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v044_finalist_selector/RESULTS.md) · [论文差异](ml/layout_refinement/experiments/versions/v044_finalist_selector/REFERENCE_NOTES.md)

v047 将action policy改成GA proposal generator：合法ECBL子代直接进入population选择，proposal菜单缓存、raw安全门和matched GA预算对齐。P0AA 加权Cost1.370184，matched GA1.366268，逐例3胜/1平/2负但普通均值更差；RL接入成功但未超过传统GA，默认入口不变。[设计](ml/layout_refinement/experiments/versions/v047_rl_proposal_ga/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v047_rl_proposal_ga/RESULTS.md)

v048 把学习决策改为在生成候选前选择实际矩形邻域。72 个内部验证实例上，相对旧 ECBL raw 搜索，加权 Cost 从 4.115936 降到 3.801935。相同邻域下，较一步模型改善 2.33%，较在线自适应调度的加权差仅 0.09%。实验入口 v038 在官方公开验证集上 100/100 合法，相对传统 v003 加权 Cost 降低 3.14%，完整 solve 合计减少 35.61%。[设计和论文映射](ml/layout_refinement/experiments/versions/v048_operator_q/DESIGN.md) · [内部对照](ml/layout_refinement/experiments/versions/v048_operator_q/RESULTS.md) · [官方公开验收](ml/initial_placement/experiments/versions/v038_operator_q/RESULTS.md)

v039 使用已发布且通过 SHA 校验的 v020 权重接入 v048。12 个内部同初值配对加权 Cost 为 1.167300 → 1.167289，0、49、99 号公开用例加权分基本一致。两组均全数合法。[权重 Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint) · [迁移实验](ml/initial_placement/experiments/versions/v039_v020_operator_q/RESULTS.md)

v040 在 v039 后追加残余接触修复，可重插入单块或同时挪动一块障碍。两组内部同初值对照相对 v039 分别改善 0.518% 和 0.589%，60/60 合法。[入口与结果](ml/initial_placement/experiments/versions/v040_v020_contacts/RESULTS.md) · [v020 初值上的 Q 消融](ml/layout_refinement/experiments/versions/v049_axis_slack_q/RESULTS.md)

v051 修正了 v020 后续训练从早期 `v004_reference.npz` 起步的问题：父权重改为当前部署的 v048 operator-Q。24 个 v020 训练起点上的微调在两组独立内部验证共 48 题上相对 v048 改善 0.0076%，11 胜 / 34 平 / 3 负，全部硬合法；收益集中且尚不替换 v040 默认入口。[设计](ml/layout_refinement/experiments/versions/v051_v020_operator_q_finetune/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v051_v020_operator_q_finetune/RESULTS.md)

v052 按“合法化 → 拓扑 → 最终几何二选一”实现受控对照。最终几何 A（v020 QP+shape/frame）在 36 题合并样本上对 B（v048+v050）为 32 胜 / 2 平 / 2 负；A 压缩到近等时预算后仍有明显质量优势。快速拓扑筛选后的 A 同样胜 B，但拓扑阶段本身不稳定，topology+A 相对 direct+A 的收益尚不能确认，因此只确定最终几何选 A，拓扑入口暂不替换默认流程。[设计](ml/layout_refinement/experiments/versions/v052_legalize_topology_geometry_ab/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v052_legalize_topology_geometry_ab/RESULTS.md)

v053 的自建拓扑 MLP 在冻结 holdout 上强制 top-1 仍回退约 0.50%，保留为负对照。v054 改回完整复用 v032 ContextRanker、45 维 Actor 上下文、raw 安全槽及原文训练目标，只把标签替换为 A 最终 Cost；拓扑预算采用预 v020 固定工作量最佳的 1024 fast-score raw beam，最终选 `raw4 + context2`。冻结 holdout 为 12 胜 / 9 平 / 0 负，加权 Cost `1.206616 → 1.202222`，改善约 0.364%，优于 context1 并接近 oracle。[复用设计](ml/layout_refinement/experiments/versions/v054_context_a_ranker/DESIGN.md) · [结果](ml/layout_refinement/experiments/versions/v054_context_a_ranker/RESULTS.md)

v055 从 Transformer 合法化后的矩形学习拓扑扩展调度，48 道内部训练题采集 223 条真实 A 回报转移。48 道内部验证题上，多步 Q 与一步模型同为 1.288351，raw 为 1.286948。实验入口 v041 在官方 0、49、99 三题 3/3 合法。[训练与内部对照](ml/layout_refinement/experiments/versions/v055_topology_a_q/RESULTS.md) · [完整入口验收](ml/initial_placement/experiments/versions/v041_topology_a_q/RESULTS.md)

官方百题上，v041 多步 Q + A 为 1.041878，匹配预算的 v042 raw + A 为 1.041567。v056 按实际终局 Cost 学习相对 raw 的多步优势，校准选择全程 raw，v043 百题复测为 1.041825。独立内部 48 题中，无门槛模型也与 raw 全平。官方同机完整 v020 为 1.036866，v039 归档最低为 1.034087。[官方多方法百题对照](ml/initial_placement/experiments/versions/v043_topology_rollout_q/RESULTS.md) · [新版训练与内部对照](ml/layout_refinement/experiments/versions/v056_topology_rollout_q/RESULTS.md)

v058 给每道内部题的两条 raw 路线分配同题完整 A 的实耗。48 题三组拓扑与几何用时均在 27.59–27.68 秒。直接完整 A 加权 Cost 为 1.235440，raw 单候选为 1.251408，raw 三候选为 1.290153。冻结入口 v045 执行完整 A，官方百题加权 Cost 为 1.034170，100/100 硬合法。[实耗对照](ml/layout_refinement/experiments/versions/v058_measured_geometry_budget/RESULTS.md) · [公开验收](ml/initial_placement/experiments/versions/v045_measured_geometry_budget/RESULTS.md)

v059 在 384 道内部题上枚举了合法化后的贴边和分组修复。在独立 96 题上，一步事后最优比同菜单贪心低 0.0539%，第二步再低 0.0273%。v060 使用三档拟合题数比较岭回归和小 MLP，最多 216 题提供 40 个候选对，校准后六组均未超过同菜单贪心。[动作枚举](ml/layout_refinement/experiments/versions/v059_contact_a_oracle/RESULTS.md) · [排序实验与复现](ml/layout_refinement/experiments/versions/v060_contact_a_ranker/RESULTS.md)

v061 去掉拓扑与几何的墙钟截止，用同样的完整 A 在 48 道内部题上测拓扑收益。1024 快评前五的实用选择改善 0.0024%，用时为直接 A 的 5.09 倍。v062 在同 12 道大规模题上扩到十六候选，改善 0.0240%，用时为直接 A 的 10.7 倍。[无时限配对](ml/layout_refinement/experiments/versions/v061_uncapped_topology/RESULTS.md) · [大规模补测](ml/layout_refinement/experiments/versions/v062_wide_uncapped_topology/RESULTS.md)

v046 直接运行无时限 A，官方公开百题均硬合法，加权 Cost 为 1.027629。与本轮 v020 的 1.037181 相比降低 0.9210%，完整 solve 用时从 172.930 秒增至 356.367 秒。[官方百题对照](ml/initial_placement/experiments/versions/v046_uncapped_geometry/RESULTS.md)

v047 将无时限 A 用在同一起点的拓扑对照上。官方公开百题的前十六保护选择从 1.027629 降至 1.025369，58 题改善，四步 raw 为 1.025956。v055 比匹配 raw 高 0.0454%，v056 与之逐题同分。各策略百题均硬合法。[完整策略对照](ml/initial_placement/experiments/versions/v047_public_uncapped_topology/RESULTS.md)

v064 在同一四步 raw 缓存上比较 raw 前三与软约束补位。48 道内部验证题加权 Cost 从 1.197839 降至 1.197775，1 胜 47 平。12 道全缓存诊断题里，保留原选择保护的事后最优比两套入围的合并池低 0.4140%。[配对结果与全缓存诊断](ml/layout_refinement/experiments/versions/v064_four_step_shortlist/RESULTS.md)

v065 使用完整 A 的终局收益训练线性排序器，保持 raw 前两名和三候选预算。新 48 道内部验证题上，排序器相对 raw 前三降 0.00971%，3 胜、44 平、1 负。软约束补位同批降 0.01161%。[独立验证](ml/layout_refinement/experiments/versions/v065_four_step_a_ranker/RESULTS.md)

v066 把训练量扩为嵌套的 24、48、72 题，比较 27 与 91 系数的同目标排序器。另取 48 道内部验证题，各模型同为 174 次 A。最低点来自 24 题线性版，相对 raw 前三降 0.00167%，三组容量差异的配对区间均跨 0。[训练量和容量对照](ml/layout_refinement/experiments/versions/v066_ranker_scale/RESULTS.md)

## 四种方案A100正式口径对比

同一A10080GB、同一checkpoint、原官方公开100题，三轮固定轮换独立完整测量。表为全部三轮均值，不挑最快/最低分。1200次全部硬合法、非负且重评分一致。[完整结果、范围、环境和证据](model_test/a100/a100_20261202_222752/RESULTS.md)。

| 方案 | 官方本地R=1 | Alpha历史时间参考 | 完整solve秒均值 |
|---|---:|---:|---:|
| final_v020 | 1.044643 | 0.739502 | 96.91 |
| initial_v048 | 1.035868 | 0.730609 | 84.88 |
| initial_v049 | 1.035266 | 0.728502 | 77.89 |
| initial_v050 | 1.033055 | 0.726797 | 78.56 |

Alpha不是组织方榜单/隐藏测试分。共享节点和限时搜索仍有波动，三轮不是独立新样本，不推断统计显著性。四种方案分别在project/model_test/；旧测量归档，不混入本次结论。

## 文件介绍

本轮 PPO 重训保留原 Actor 的拓扑搜索职责：v018 对齐实际候选排序与末端尺寸优化，v019 检验相对确定搜索的回报基线。v018 固定工作量对旧策略改善 0.619%，未稳定胜过无 Actor；v019 新抽样对照反而回退 0.070%。两版均完成训练及公开基本验收，121 项相关检查通过，保留 v032 为 PPO 研究默认入口。v017 的候选选择器改造已停止采用，并补齐与旧策略的直接实测。[完整报告及重复题审计](docs/GRAPH_PPO_RETRAIN_20261124.md)

以下逐个列出当前版本的文件。官方根目录资料保持原样，项目改动限于project/。旧实验可从Git历史7a446fa追溯，当前不分发开发脚本和过期算法副本。

```text
project/
├── docs/
│   ├── evidence/
│   │   ├── CLEAN_SELECTION.json  具名实验、审计或性能证据与指纹
│   │   └── DATA_AUDIT.json  具名实验、审计或性能证据与指纹
│   ├── official/
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   └── alpha_median_runtimes.csv  具名实验或官方参考的逐例表
│   ├── DATA_PROTOCOL.md  该主题的协议、来源、实施及复现说明
│   ├── FINAL_REPORT.md  该主题的协议、来源、实施及复现说明
│   ├── GRAPH_PPO_RETRAIN_20261124.md  纠正PPO职责迁移，汇总原拓扑Actor重训、对照及局限
│   ├── GUIDED_TOPOLOGY_EVALUATION_20261123.md  大候选池与延迟精评的消融、真实搜索量和质量回退诊断
│   ├── PPO_DIAGNOSIS_20261123.md  现有PPO瓶颈、配对诊断与下一轮消融计划
│   ├── PPO_RETRAIN_20261124.md  现有PPO失效原因、新任务对齐及独立重训方案
│   ├── QUALITY_TARGET_ALIGNMENT_20261123.md  参考校准、优化后预测、选择错序和完整布局质量的分层验证
│   ├── RL_GRAPH_TRAINING_V1.md  保持13/36输入和拓扑搜索职责的图排名PPO训练协议
│   ├── RL_HANDOFF.md  该主题的协议、来源、实施及复现说明
│   ├── RL_HANDOFF_V2.md  该主题的协议、来源、实施及复现说明
│   ├── RL_OBSERVATION_V2.md  完整软约束统计、13/36维输入和v2策略权重协议
│   ├── RL_QUALITY_BUDGET_V2.md  计划LP数条件输入、前缀目标和实际工作量计数协议
│   ├── RL_QUALITY_TARGET_V1.md  统一官方gap形式、固定预测参考与优化后质量监督协议
│   ├── RL_SEARCH_V3.md  该主题的协议、来源、实施及复现说明
│   ├── RL_SEARCH_V4.md  拓扑候选图、规范解码、快筛预算与延迟尺寸精评协议
│   ├── RL_SEARCH_V5.md  实际矩形邻域、固定 room 初始 LP 和算子 Q 预算协议
│   ├── RL_SEARCH_V6.md  v020 残余贴边、分组、单轴精修及质量守卫
│   ├── RL_SEARCH_V7.md  Transformer 合法化、拓扑调度和终局几何 A 的交接协议
│   ├── RL_SELECTION_PPO_V1.md  精评选择Actor/Critic、历史最优奖励及缓存交互计数协议
│   ├── SOFT_OBSERVATION_EVALUATION_20261123.md  新版PPO双种子质量、软约束、时间与布局对照结果
│   ├── TRANSFORMER_TRAINING.md  该主题的协议、来源、实施及复现说明
│   ├── environment-a100-v057.txt  对应运行环境的固定依赖
│   ├── environment-a100.txt  对应运行环境的固定依赖
│   └── environment-windows-cpu.txt  对应运行环境的固定依赖
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   ├── v020_refined_reference/
│   │   │   │   │   ├── alpha_reference/
│   │   │   │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │   │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v020_refined_reference__my_optimizer__cases_0-49-99__20261125_215239_262672_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v020_refined_reference__my_optimizer__cases_all100__20261126_021123_735885_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v020_refined_reference__my_optimizer__cases_all100__20261126_092253_515085_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINT.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── CHECKPOINT.md  该主题的协议、来源、实施及复现说明
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │   │   │   ├── PROFILE.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── PROXY_CALIBRATION.json  仅训练数据拟合的输入代理校准
│   │   │   │   │   ├── QUALITY_AUDIT.json  逐例质量比较及保护条件审计
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── conic.py  位置/形状联合面积锥合法化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程分组接触修复
│   │   │   │   │   ├── continuous.py  中心/共享形状的连续候选优化
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── loss.py  原训练监督、几何和位移目标
│   │   │   │   │   ├── model.py  神经网络架构和预测头
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── neighborhood.py  共享形状、可移动外框与线长支撑平面搜索
│   │   │   │   │   ├── output.py  面积/共享形状解码和固定几何恢复
│   │   │   │   │   ├── polish.py  固定尺寸QP、原始指标与质量保护
│   │   │   │   │   ├── proxy.py  输入/原神经输出特征和训练参考成本代理
│   │   │   │   │   ├── scanline.py  逐位等价的Numba扫描线候选
│   │   │   │   │   └── topology.py  分离DAG的提取、验证或传递边约简
│   │   │   │   ├── v023_topology_ppo/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── README.md  目录入口、文件级介绍与修改位置
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v032_deferred_quality/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v032_deferred_quality__my_optimizer__cases_0-49-99__20261123_185452_064784_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v032_deferred_quality__my_optimizer__cases_0-49-99__20261125_201411_421633_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v038_operator_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v038_operator_q__my_optimizer__cases_0-49-99__20261125_201348_642330_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v038_operator_q__my_optimizer__cases_all100__20261125_201446_200203_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v039_v020_operator_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── paired_20261125_215114/
│   │   │   │   │   │   │   └── internal_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   ├── v039_v020_operator_q__my_optimizer__cases_0-49-99__20261125_215254_870662_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v039_v020_operator_q__my_optimizer__cases_all100__20261125_224259_656745_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v040_v020_contacts/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v040_v020_contacts__my_optimizer__cases_0-49-99__20261125_223620_241530_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v040_v020_contacts__my_optimizer__cases_all100__20261125_223715_882010_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v040_v020_contacts__my_optimizer__cases_all100__20261125_224643_241601_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v041_topology_a_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v041_topology_a_q__my_optimizer__cases_0-49-99__20261126_013120_715934_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v041_topology_a_q__my_optimizer__cases_all100__20261126_014520_085618_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v042_topology_a_raw/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v042_topology_a_raw__my_optimizer__cases_all100__20261126_015340_788879_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v043_topology_rollout_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v043_topology_rollout_q__my_optimizer__cases_all100__20261126_021538_765403_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v044_shared_geometry_budget/
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── polish.py  固定尺寸QP、原始指标与质量保护
│   │   │   │   ├── v045_measured_geometry_budget/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v045_measured_geometry_budget__my_optimizer__cases_all100__20261126_025602_866482_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v045_measured_geometry_budget__my_optimizer__cases_all100__20261127_002136_677596_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v046_uncapped_geometry/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v046_uncapped_geometry__my_optimizer__cases_all100__20261126_091438_414803_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v047_public_uncapped_topology/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v047_public_uncapped_topology__my_optimizer__cases_all100__20261126_094233_671169_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       ├── portfolio.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v048_exact_geometry/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261127_internal48_warm/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v048_exact_geometry__my_optimizer__cases_all100__20261127_002431_446408_seed20261011/
│   │   │   │   │   │   │   ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v048_exact_geometry__my_optimizer__cases_all100__20261202_011539_441339_seed20261011/
│   │   │   │   │   │   │   ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v048_exact_geometry__my_optimizer__cases_all100__20261202_014106_589909_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── sweep.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v049_timed_contact_repair/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261202_014106_202_public_paired_retest/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_internal36/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_public_paired/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v049_timed_contact_repair__my_optimizer__cases_all100__20261202_012152_347012_seed20261011/
│   │   │   │   │   │   │   ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v049_timed_contact_repair__my_optimizer__cases_all100__20261202_014259_588131_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── timing_probe/
│   │   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── repair.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v050_ecbl_slot_search/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261202_internal24/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_internal36/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_public_paired/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v050_ecbl_slot_search__my_optimizer__cases_all100__20261202_031953_894234_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── timing_probe/
│   │   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │   │   │   └── slots.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v051_residual_cone/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261202_development12/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_internal24/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_public_paired/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_residual9/
│   │   │   │   │   │   │   ├── gate_replay.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_topology_ablation/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v051_residual_cone__my_optimizer__cases_0-49-99__20261202_130521_408042_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── timing_probe/
│   │   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v052_compiled_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_internal.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── audit_operators.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── profile_internal.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v053_compiled_contacts/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_operators.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── position.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v054_eager_kernels/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v055_preserved_refinement/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_fixed_stage.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v056_sparse_legalization/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_fixed_stage.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── conic.py  位置/形状联合面积锥合法化
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v057_preserved_refinement/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit_fixed_stage.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   └── v058_monotone_terminal/
│   │   │   │       ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │       ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │       └── audit_terminal.py  该模块对应的数据、模型或几何实现
│   │   │   └── INDEX.md  全部正式运行及结果索引
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── SELECTED.json  具名实验、审计或性能证据与指纹
│   │   ├── fetch_transformer_data.py  固定原始分片下载和SHA校验
│   │   ├── requirements-test.txt  OSQP 0.6 compatibility dependency for legacy initial-placement tests
│   │   ├── train_transformer.py  单GPU训练、内部验证和恢复
│   │   └── transformer_dataset.py  原始分片、审计绑定、允许几何和干净划分
│   ├── layout_refinement/
│   │   ├── experiments/
│   │   │   └── versions/
│   │   │       ├── v001_lp_geometry/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── checks.py  实际矩形硬检查和三类软约束违反统计
│   │   │       │   ├── contracts.py  阶段输入适配、掩码、配置和结果类型
│   │   │       │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │       │   ├── objective.py  固定输入尺度的搜索代理目标
│   │   │       │   ├── topology.py  分离DAG的提取、验证或传递边约简
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v002_fixed_rooms/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── checks.py  实际矩形硬检查和三类软约束违反统计
│   │   │       │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │       │   ├── rooms.py  固定room分区、给定尺寸和block映射校验
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v003_topology_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── ecbl.py  ECBL三序列、空房间和墙约束图解码
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── infer.py  从初值或合成输入执行轮末评价推理
│   │   │       │   ├── ppo.py  分类策略、价值估计、GAE与PPO更新
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v004_floorset_training/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v005_groupflow_training/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v006_annealed_sizing/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v007_annealed_reward_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── checkpoint.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v008_sizing_first/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── topology_ablation.py  不限时比较拓扑搜索与等次数尺寸重启
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v010_soft_observation/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── inference.py  尺寸优先推理和新版策略观测
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v011_guided_topology/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── screening.py  输入代理快评分与向量化软约束统计
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v012_budgeted_guided/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v013_calibrated_quality/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── features.py  允许输入与精评前原始拓扑的显式质量特征
│   │   │       │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │       │   ├── greedy.py  统一目标下的初始尺寸与局部贪心评价
│   │   │       │   ├── models.py  质量回归/树集成模型及严格权重模式
│   │   │       │   ├── objective.py  固定输入尺度的搜索代理目标
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       ├── v014_bounded_quality/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── models.py  质量回归/树集成模型及严格权重模式
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v015_deferred_quality/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v016_work_control/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── FIXED_WORK.json  三方法等实际LP量对照、聚类区间和完整性审计
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── TIMED_WORK.json  独立限时对照、实际LP量及配对聚类统计
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── engine.py  固定工作量搜索、LP前缀及限时预算调度
│   │   │       │   ├── greedy.py  统一目标下的初始尺寸与局部贪心评价
│   │   │       │   ├── model.py  计划LP预算条件树模型的角色与目标加载校验
│   │   │       │   └── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       ├── v017_selection_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── INTERNAL_TABLES.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── PREVIOUS_COMPARISON.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── STATUS.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── features.py  Grouping/MIB/边界及墙松弛统计与预算上下文
│   │   │       │   ├── policy.py  94/178维选择Actor/Critic与严格新权重格式
│   │   │       │   ├── search.py  统一候选池、原始最佳保护和PPO真实精评调度
│   │   │       │   ├── simulator.py  仅在动作执行后揭示结果的反事实选择环境
│   │   │       │   └── train.py  纯PPO、监督热启动及热启动后PPO的整题留出训练
│   │   │       ├── v018_graph_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── EVALUATION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── inference.py  原GuidedTopologyRefiner与新奖励权重元数据的严格加载
│   │   │       │   ├── rollout.py  完整候选随机排序、原拓扑搜索规则与真实末端尺寸评价
│   │   │       │   └── train.py  保留拓扑Actor职责、对齐实际搜索及最终尺寸评价的PPO训练
│   │   │       ├── v019_graph_advantage/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── EVALUATION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── train.py  保留拓扑Actor职责、对齐实际搜索及最终尺寸评价的PPO训练
│   │   │       ├── v020_reference_graph_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_p0_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0.py  无GroupFlow参考初值的候选oracle、动作收益和多搜索种子P0审计
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── runtime.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v022_structural_actor_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_p0d_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0d.py  固定LP比较raw、旧Actor和结构观测新Actor的P0D审计
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── observation.py  v3菜单结构Actor观测、v2迁移和raw边际奖励
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v023_rank_supervised_actor_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_rank_supervised_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0e.py  固定LP比较raw、旧Actor、排序监督Actor和监督后PPO的P0E审计
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── finetune_ppo.py  从排序监督Actor继续raw边际PPO微调
│   │   │       │   ├── labels.py  参考扰动菜单的候选分层选择和真实post-sizing标签
│   │   │       │   ├── ranking.py  pairwise/listwise Actor梯度、更新和排序验证指标
│   │   │       │   └── train_ranker.py  按内部验证菜单选择post-sizing排序监督检查点
│   │   │       ├── v024_cross_menu_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_cross_menu_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0f.py  固定LP比较raw、局部Actor、跨菜单1/2名额和混合入围的P0F审计
│   │   │       │   ├── cross_ranking.py  同题跨菜单候选标签、训练和排序验证指标
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── train_cross.py  跨菜单pairwise/listwise Actor训练和检查点选择
│   │   │       ├── v028_cache_oracle/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_cache_oracle/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0i.py  固定搜索图的32候选sampled oracle覆盖审计
│   │   │       │   └── basket.py  raw/Actor/动作来源/深度/分位确定性候选入篮
│   │   │       ├── v029_tail_supervision/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_tail_supervision/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0j.py  raw、直接Actor及尾部恢复模型的固定LP审计
│   │   │       │   ├── collect_tail.py  训练与验证尾部候选标签采集入口
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── tail_data.py  完整raw缓存分位候选及真实post-sizing标签
│   │   │       │   ├── tail_ranking.py  保留全缓存raw排名的硬负样本pairwise训练
│   │   │       │   ├── tail_value.py  显式全缓存raw排名恢复评分与校准分类器
│   │   │       │   ├── train_tail.py  尾部硬负样本Actor训练和验证选择
│   │   │       │   ├── train_tail_classifier.py  尾部恢复概率训练与阈值校准
│   │   │       │   └── train_tail_value.py  尾部恢复评分拟合和独立验证
│   │   │       ├── v030_control_baselines/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_equal_lp_controls/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── audit_p0k.py  等实际LP的raw优先、随机拓扑与纯尺寸控制审计
│   │   │       ├── v032_context_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_context_ranker/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0m.py  raw、Actor、线性和上下文神经候选恢复对照
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── ranker.py  候选上下文神经MLP、排序训练和验证指标
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v033_replay_q/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_replay_q/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0n.py  raw、Q最终名额与Q控制图搜索固定LP审计
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── features.py  允许输入与精评前原始拓扑的显式质量特征
│   │   │       │   ├── q_model.py  候选Q网络、replay、目标网络和Bellman训练
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── trajectory.py  连续局部搜索邻居精评、即时奖励和状态转移
│   │   │       ├── v034_groupflow_scale/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_groupflow_scale/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── audit_p0o.py  GroupFlow初值、固定尺寸及拓扑/Q搜索的等LP放大对照
│   │   │       ├── v039_relational_lookahead/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0t_full_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0t.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── p0t_full_secondseed_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0t.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0t_full_thirdseed_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0t.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0t.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect_actual.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── features.py  允许输入与精评前原始拓扑的显式质量特征
│   │   │       │   ├── operators.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── portfolio.py  残余软约束候选组合的内部研究
│   │   │       │   ├── q_model.py  候选Q网络、replay、目标网络和Bellman训练
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v040_hypergraph_ga_rl/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0u_final_pilot_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0u_final_secondseed_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0u.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── genome.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── hypergraph.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v041_semantic_ga_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0u_final_pilot_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── p0u_final_secondseed_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── p0u_parent_policy_seed1_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0u_parent_policy_seed2_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0u.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── genome.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── hypergraph.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v042_sizing_aware_accept_reject/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0v_population_pilot_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0v_population_threshold0_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0u.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── genome.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── hypergraph.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v043_action_attention_refinement/
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0w.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── cbl.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v044_finalist_selector/
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0x.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect_archive.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── selector.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v047_rl_proposal_ga/
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0aa.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v048_operator_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_36/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_relabel/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_runtime_recheck/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_unseen_scales_36/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── audit.py  同初值的调度消融与旧 ECBL 搜索对照
│   │   │       │   ├── cases.py  受审计内部原始分片与 GroupFlow 初值
│   │   │       │   ├── moves.py  实际矩形的扫描线落位、交换、线长和软违反评分
│   │   │       │   ├── policy.py  掩码算子价值网络及冻结权重加载
│   │   │       │   ├── rewards.py  用训练分片参考尺度重算已采集的奖励
│   │   │       │   ├── search.py  固定 room LP 起点、邻域预算、状态转移及调度消融
│   │   │       │   └── train.py  全可用邻域反事实回放与拟合 Q
│   │   │       ├── v049_axis_slack_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_36/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_training/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  同初值固定顺序、一步模型及多步 Q 消融
│   │   │       │   ├── cases.py  内部审计分片及冻结 v020 合法初值
│   │   │       │   ├── lp.py  单轴位置、共享尺寸与线长的稀疏 LP
│   │   │       │   ├── policy.py  横纵轴对称特征和拟合动作价值
│   │   │       │   ├── search.py  单轴动作掩码、硬约束与参考无关质量验收
│   │   │       │   └── train.py  真实训练目标的反事实转移与离线拟合 Q
│   │   │       ├── v050_residual_contacts/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_36/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_unseen_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  同 v020 初值下单独修复和 v039 后续修复的配对
│   │   │       │   └── search.py  贴边与分组接触面的自由区间、单块和双块重插入
│   │   │       ├── v051_v020_operator_q_finetune/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_internal_24_rerun/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_unseen_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  v020、父 Q、参考尺度与微调 Q 的角色和指纹
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  48 题内部证据与不替换 v040 默认入口的决定
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit.py  v020、v048 父策略与 v051 微调策略的同初值配对
│   │   │       │   └── train.py  从 v048 已选 Q 继续训练 v020 六邻域反事实转移
│   │   │       ├── v052_legalize_topology_geometry_ab/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_12/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_internal_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_internal_24_fastA/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_smoke/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  最终几何选择、近等时预算与暂缓拓扑集成的决定
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit.py  相同合法化/拓扑输入上的 v020 与 v048+v050 几何 A/B
│   │   │       │   └── pipeline.py  Transformer 仅合法化、ECBL 拓扑筛选及两套最终几何器
│   │   │       ├── v053_topology_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_fresh_validation/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training_conservative/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training_holdout/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_training_unanchored_failure/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  自建 MLP top-1 回退与 oracle 空间分析
│   │   │       │   ├── SELECTION.json  自建排序器不采用并转向 v054 的决定
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collection.py  自建 v011 拓扑候选池与 A 最终 Cost 标签采集
│   │   │       │   ├── evaluate.py  自建排序器的新训练分片 holdout 评价
│   │   │       │   ├── ranker.py  未复用已有 RL 的残差 MLP、线性模型和根安全门失败基线
│   │   │       │   └── train.py  自建拓扑 A-Cost 排序器训练与冻结验证
│   │   │       ├── v054_context_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training_holdout_rerun/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_holdout_1024/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_training_1024/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  1024 beam + context2 集成候选、复用关系与未公开验收边界
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collection.py  复用 CrossMenuEnvironment 与 45 维 Actor 特征，以 A Cost 标注拓扑候选
│   │   │       │   ├── evaluate.py  冻结 holdout 上的原 ContextRanker 离线与端到端评价
│   │   │       │   └── train.py  复用 v032 ContextRanker 和 raw 安全槽，在 1024 beam 上训练 A-Cost 排序
│   │   │       ├── v055_topology_a_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_internal_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_unseen_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  同合法化初值、等预算调度对照和 A 耗时计入
│   │   │       │   ├── cases.py  冻结 Transformer 合法化输出及内部数据审计
│   │   │       │   ├── policy.py  训练动作支持掩码和有限步拟合 Q
│   │   │       │   ├── search.py  ECBL 前沿调度和拓扑候选在 A 后的验收
│   │   │       │   └── train.py  反事实拓扑展开和真实 A 回报拟合
│   │   │       ├── v056_topology_rollout_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_holdout_48/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_training/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v057_shared_geometry_budget/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_internal_48/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_profile_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── profile.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v058_measured_geometry_budget/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_internal_48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v059_contact_a_oracle/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_analysis/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_pilot_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_train_288/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_validation_96/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── analyze.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v060_contact_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_train_curve/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_validation_96/
│   │   │       │   │       ├── gate_ablation.json  具名实验、审计或性能证据与指纹
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── evaluate.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v061_uncapped_topology/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_internal_48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v062_wide_uncapped_topology/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_large_12/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   └── audit.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v063_public_uncapped_topology/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v064_four_step_shortlist/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_internal48_cache12/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v065_four_step_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_train24_val48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       └── v066_ranker_scale/
│   │   │           ├── runs/
│   │   │           │   └── 20261126_train72_val48/
│   │   │           │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │           ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │           └── curve.py  该模块对应的数据、模型或几何实现
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   ├── model.py  神经网络架构和预测头
│   │   ├── requirements-geometry.txt  独立几何后端和合成检查的固定依赖
│   │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   └── train.py  该模块对应的数据、模型或几何实现
│   └── README.md  目录入口、文件级介绍与修改位置
├── model_test/
│   ├── a100/
│   │   ├── a100_20261202_222144/
│   │   │   ├── ENVIRONMENT_INVALIDATED.json  具名实验、审计或性能证据与指纹
│   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   ├── failure.json  具名实验、审计或性能证据与指纹
│   │   │   ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │   └── run_a100_original.py  该模块对应的数据、模型或几何实现
│   │   └── a100_20261202_222752/
│   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │       ├── protocol_audit.json  具名实验、审计或性能证据与指纹
│   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── acceleration/
│   │   ├── a100/
│   │   │   └── speed_20261203_221227/
│   │   │       ├── ADOPTION.json  具名实验、审计或性能证据与指纹
│   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       ├── initialization_audit.json  具名实验、审计或性能证据与指纹
│   │   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   ├── baseline_v050/
│   │   │   └── a100/
│   │   │       └── speed_20261203_221227/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── compiled_v057/
│   │   │   └── a100/
│   │   │       └── speed_20261203_221227/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   └── README.md  目录入口、文件级介绍与修改位置
│   ├── batches/
│   │   └── 20261202_220206/
│   │       ├── casewise_vs_v020.json  具名实验、审计或性能证据与指纹
│   │       ├── comparison.csv  具名实验或官方参考的逐例表
│   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │       ├── per_case_comparison.csv  具名实验或官方参考的逐例表
│   │       ├── resume.json  具名实验、审计或性能证据与指纹
│   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── final_v020/
│   │   ├── a100/
│   │   │   ├── a100_20261202_222144/
│   │   │   │   └── round_1/
│   │   │   │       ├── run/
│   │   │   │       │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       ├── scores/
│   │   │   │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │       │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │   │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── initial_v048/
│   │   ├── a100/
│   │   │   ├── a100_20261202_222144/
│   │   │   │   └── round_1/
│   │   │   │       ├── run/
│   │   │   │       │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       ├── scores/
│   │   │   │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │       │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │   │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── initial_v049/
│   │   ├── a100/
│   │   │   ├── a100_20261202_222144/
│   │   │   │   └── round_1/
│   │   │   │       ├── run/
│   │   │   │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── initial_v050/
│   │   ├── a100/
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── timing_reference/
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── alpha_top5.csv  具名实验或官方参考的逐例表
│   │   ├── estimated_final_medians.csv  具名实验或官方参考的逐例表
│   │   ├── score_scenarios.py  该模块对应的数据、模型或几何实现
│   │   └── sources.json  具名实验、审计或性能证据与指纹
│   ├── .gitattributes  归档源、证据、校准和时间表的字节保护
│   ├── .gitignore  数据、权重和完整输出的忽略规则
│   ├── CPU_ARCHIVE_20261202.md  该主题的协议、来源、实施及复现说明
│   ├── README.md  目录入口、文件级介绍与修改位置
│   ├── casewise_vs_v020.json  具名实验、审计或性能证据与指纹
│   ├── comparison.csv  具名实验或官方参考的逐例表
│   ├── comparison.json  具名实验、审计或性能证据与指纹
│   ├── per_case_comparison.csv  具名实验或官方参考的逐例表
│   ├── repository_state.json  具名实验、审计或性能证据与指纹
│   ├── repository_state_a100.json  具名实验、审计或性能证据与指纹
│   ├── run_a100.py  该模块对应的数据、模型或几何实现
│   ├── run_acceleration_a100.py  该模块对应的数据、模型或几何实现
│   ├── run_comparison.py  该模块对应的数据、模型或几何实现
│   ├── summarize_a100.py  该模块对应的数据、模型或几何实现
│   └── summarize_acceleration.py  该模块对应的数据、模型或几何实现
├── scripts/
│   ├── ablate_deferred_quality.py  相同拓扑缓存与固定LP/尺寸次数的质量预测隔离复核
│   ├── analyze_work_control.py  多种子配对成本与按原始题聚类的bootstrap统计
│   ├── audit_calibrated_selection.py  历史冻结布局的最终选择错序复核
│   ├── audit_data_split.py  原始样本级重复/共享几何及公开重合审计
│   ├── audit_ppo.py  冻结策略、梯度、动作分布与等预算随机对照的内部审计
│   ├── benchmark_bounded_quality.py  校准原始评分与有界质量预测的配对内部对照
│   ├── benchmark_budgeted_quality.py  旧入口、预算调度及预算预测的重复限时比较
│   ├── benchmark_calibrated_quality.py  目标校准与优化后预测的四组同预算内部对照
│   ├── benchmark_deferred_quality.py  原始前沿搜索后预测入围的配对内部对照
│   ├── benchmark_graph_advantage.py  新题比较原Actor、关闭Actor及两轮同职责重训权重
│   ├── benchmark_graph_ppo.py  原推理实现内比较旧Actor、关闭Actor及重训拓扑Actor
│   ├── benchmark_guided_topology.py  原8/64候选与拓扑快筛的同预算内部对照
│   ├── benchmark_holdout.py  干净内部原始任务与显式变体的完整求解比较
│   ├── benchmark_selection_ppo.py  新PPO、监督热启动及原始排序的实际等LP布局对照
│   ├── benchmark_soft_observation.py  旧新PPO同初值、预算和种子的内部布局效果对照
│   ├── benchmark_work_control.py  固定拓扑、无Actor和Actor搜索的等实际LP多题对照
│   ├── collect_budgeted_quality.py  完整拓扑、原始几何及1/2/4/8/16次LP前缀采集
│   ├── collect_post_sizing_quality.py  精评前观测与真实拓扑尺寸优化结果采集
│   ├── collect_selection_ppo.py  全候选真实LP结果和无未来标签输入的选择PPO训练表
│   ├── compare_selection_previous.py  补齐v017与原v032的同初值同实际工作量直接对照
│   ├── evaluate_selection_ppo.py  训练内选权重后独立对照原始、随机、监督与PPO选择
│   ├── experiment_store.py  归档指纹、不可变版本和结果索引
│   ├── fit_bounded_post_quality.py  训练整题留出选择有界树预测及分歧惩罚
│   ├── fit_budgeted_quality.py  按完整训练题选择预算条件树模型并独立验证
│   ├── fit_layout_quality_references.py  允许输入的参考尺度拟合与干净内部验证误差
│   ├── fit_post_sizing_quality.py  完整训练题分组的优化后预测和入围遗憾选择
│   ├── fit_quality_proxies.py  3000训练例双代理拟合、1024内部例只验证
│   ├── plot_soft_observation.py  配对布局的最大改善、最大回退与大规模图示
│   ├── run_ppo.py  一键运行PPO演示或两阶段训练并生成结果摘要
│   ├── score_report.py  按固定官方Alpha历史时间表重算各指标
│   ├── summarize_graph_retraining.py  核验物理工作量及源指纹，汇总模型与公开前冻结决定
│   ├── summarize_selection_ppo.py  真实几何监督、PPO交互及成对布局的完整性汇总
│   ├── test_optimizer.py  统一官方输入、完整solve计时和坐标重评分
│   └── update_file_inventory.py  根据Git维护README的每文件目录树
├── tests/
│   ├── test_action_attention_refinement.py  对应算法与接口的自动检查
│   ├── test_annealed_sizing.py  对应算法与接口的自动检查
│   ├── test_axis_slack_q.py  对应算法与接口的自动检查
│   ├── test_bounded_quality.py  对应算法与接口的自动检查
│   ├── test_budgeted_guided.py  对应算法与接口的自动检查
│   ├── test_cache_oracle.py  对应算法与接口的自动检查
│   ├── test_calibrated_quality.py  对应算法与接口的自动检查
│   ├── test_contact_a_oracle.py  对应算法与接口的自动检查
│   ├── test_context_ranker.py  对应算法与接口的自动检查
│   ├── test_control_baselines.py  对应算法与接口的自动检查
│   ├── test_cross_menu_ranker.py  对应算法与接口的自动检查
│   ├── test_data_split.py  对应算法与接口的自动检查
│   ├── test_deferred_quality.py  对应算法与接口的自动检查
│   ├── test_ecbl_ppo.py  对应算法与接口的自动检查
│   ├── test_exact_geometry.py  对应算法与接口的自动检查
│   ├── test_experiment_store.py  对应算法与接口的自动检查
│   ├── test_final_geometry.py  对应算法与接口的自动检查
│   ├── test_finalist_selector.py  对应算法与接口的自动检查
│   ├── test_fixed_rooms.py  对应算法与接口的自动检查
│   ├── test_floorset_ppo_training.py  对应算法与接口的自动检查
│   ├── test_four_step_shortlist.py  对应算法与接口的自动检查
│   ├── test_graph_advantage.py  训练控制变量不改变期望策略梯度的精确枚举检查
│   ├── test_graph_ppo.py  对应算法与接口的自动检查
│   ├── test_groupflow.py  对应算法与接口的自动检查
│   ├── test_groupflow_scale.py  对应算法与接口的自动检查
│   ├── test_guided_topology.py  对应算法与接口的自动检查
│   ├── test_hypergraph_ga_rl.py  对应算法与接口的自动检查
│   ├── test_operator_q.py  对应算法与接口的自动检查
│   ├── test_rank_supervised_actor_ppo.py  对应算法与接口的自动检查
│   ├── test_reference_ecbl_slots.py  对应算法与接口的自动检查
│   ├── test_reference_graph_ppo.py  对应算法与接口的自动检查
│   ├── test_relational_lookahead.py  对应算法与接口的自动检查
│   ├── test_replay_q.py  对应算法与接口的自动检查
│   ├── test_residual_cone.py  对应算法与接口的自动检查
│   ├── test_residual_contacts.py  对应算法与接口的自动检查
│   ├── test_rl_geometry.py  对应算法与接口的自动检查
│   ├── test_rl_proposal_ga.py  对应算法与接口的自动检查
│   ├── test_selection_ppo.py  对应算法与接口的自动检查
│   ├── test_semantic_ga_ppo.py  对应算法与接口的自动检查
│   ├── test_shared_geometry_budget.py  对应算法与接口的自动检查
│   ├── test_sizing_aware_accept_reject.py  对应算法与接口的自动检查
│   ├── test_sizing_first.py  对应算法与接口的自动检查
│   ├── test_soft_observation.py  对应算法与接口的自动检查
│   ├── test_structural_actor_ppo.py  对应算法与接口的自动检查
│   ├── test_tail_supervision.py  对应算法与接口的自动检查
│   ├── test_timed_contact_repair.py  对应算法与接口的自动检查
│   ├── test_topology_a_q.py  对应算法与接口的自动检查
│   ├── test_topology_a_ranker.py  对应算法与接口的自动检查
│   ├── test_topology_rollout_q.py  对应算法与接口的自动检查
│   ├── test_transformer.py  对应算法与接口的自动检查
│   ├── test_uncapped_topology.py  对应算法与接口的自动检查
│   ├── test_v020_operator_q_finetune.py  对应算法与接口的自动检查
│   └── test_work_control.py  对应算法与接口的自动检查
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   ├── v002_groupflow/
│   │   │   │   ├── runs/
│   │   │   │   │   ├── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   └── v002_groupflow__my_optimizer__cases_all100__20261123_011909_624006_seed20261011/
│   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   └── v003_groupflow_sizing/
│   │   │       ├── runs/
│   │   │       │   ├── v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261123_024725_761451_seed20261011/
│   │   │       │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261125_201359_072459_seed20261011/
│   │   │       │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   └── v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011/
│   │   │       │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── INDEX.md  全部正式运行及结果索引
│   │   └── README.md  目录入口、文件级介绍与修改位置
│   └── README.md  目录入口、文件级介绍与修改位置
├── .gitattributes  归档源、证据、校准和时间表的字节保护
├── .gitignore  数据、权重和完整输出的忽略规则
├── AGENTS.md  版本保护、数据隔离和单GPU工作约定
├── GUIDE.md  官方接口、环境和统一验收命令
└── README.md  目录入口、文件级介绍与修改位置
```
