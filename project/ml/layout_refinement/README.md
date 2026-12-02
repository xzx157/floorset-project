# 布局改进网络

本阶段的 v003 使用 ECBL 和 PPO 改进第一阶段合法布局。训练逐步调用尺寸搜索获得奖励，推理每轮只在终点调用一次尺寸搜索。每个候选尺寸先重新解码 rooms，再调用 v002 位置 LP 优化块在 room 内的偏移。v023 将这套搜索接到 v020 第一阶段。

v004 增加 FloorSet-Lite 参考布局扰动预训练，以及从已有 PPO 检查点出发、用 v020 初值继续训练的入口。

v006 在固定 ECBL 拓扑下做尺寸退火，最多 512 次新提案并对入围尺寸求位置 LP。v025 用冻结的 GroupFlow 微调权重串起完整推理。还提供固定初始拓扑的低温尺寸搜索入口。[设计与复现](experiments/versions/v006_annealed_sizing/DESIGN.md) · [对照结果](experiments/versions/v006_annealed_sizing/RESULTS.md)

v007 接续 v005 权重，用 v006 的近零温尺寸评价重新训练 PPO。v026 从新检查点读取尺寸配置进行推理。[训练与验证命令](experiments/versions/v007_annealed_reward_ppo/DESIGN.md) · [重训结果](experiments/versions/v007_annealed_reward_ppo/RESULTS.md)

v008 优先用完整尺寸评价优化初始拓扑，再按实测耗时预留下一次轮末评价。v027 在官方入口启用此预算分配。[预算设计与复现](experiments/versions/v008_sizing_first/DESIGN.md) · [对照结果](experiments/versions/v008_sizing_first/RESULTS.md)

v010 补入三类软约束违反统计、总 V_rel 与候选变化。Critic 为 13 维、Actor 为每候选 36 维，训练和推理共享原始布局观测，不新增 LP。v028 对接新的 v2 检查点。[观测协议](../../docs/RL_OBSERVATION_V2.md) · [迁移与训练](experiments/versions/v010_soft_observation/DESIGN.md)。完整接触图、逐模块边界需求和墙路径仍是后续结构特征，不属于此次统计补齐。

当前短训练权重的 24 题 × 2 搜索种子配对测试：新/旧 PPO Cost 为 4.241397/4.242200，下降 0.01894%，3 胜 44 平 1 负；大规模结果仍相同。[布局效果与对照图](../../docs/SOFT_OBSERVATION_EVALUATION_20261123.md)

v011/v012 将推理改为“64 候选结构化生成与 Actor 先验 → 去重拓扑快筛 → 少量入围者尺寸精评”，最多 4096 个新编码快分。v011 保留完整精评时间预留原型；v012/v029 允许剩余时间内的最后精评，避免大例筛完却没有入围精评。现有 Critic 不作绝对质量分，使用输入代理 J 快评。[v4 协议](../../docs/RL_SEARCH_V4.md) · [原型](experiments/versions/v011_guided_topology/DESIGN.md) · [预算修正](experiments/versions/v012_budgeted_guided/DESIGN.md)

v012 在 12 题 × 两个种子的对照中取得 15 胜 / 7 平 / 2 负，但加权 Cost 回退 0.3843%，保留为实验入口。平均约 674 个新编码获得快评分，当前代理与官方归一化仍有偏差，Actor 未按新搜索图重训。[实际质量与计数](../../docs/GUIDED_TOPOLOGY_EVALUATION_20261123.md)

v013/v030 统一原始尺寸筛选、几何候选、尺寸候选和最终选择的官方 gap 形式，参考线长/面积只由允许输入预测。另用真实尺寸评价结果监督优化后质量，供拓扑前沿和入围排序使用。原 Actor 仍是冻结先验。[质量目标协议](../../docs/RL_QUALITY_TARGET_V1.md) · [设计](experiments/versions/v013_calibrated_quality/DESIGN.md)

首轮完整对照中，统一目标 Cost 为 4.485326，同轮 v012 为 4.606764；原优化后回归器因外推乐观回退到 4.682104，所以 v030 固定关闭它。v014/v031 用有界树集成复用同一训练监督，独立评测预测误差和完整布局收益。[完整结果](../../docs/QUALITY_TARGET_ALIGNMENT_20261123.md)

当前 PPO 研究入口采用 **v015/v032**：原始校准分构图，只在搜索后预测最多 24 个不同候选，优先精评原始最好候选。固定拓扑缓存及 448 次 LP 的四题对照为 2 胜 / 2 平、Cost 改善 0.246%；限时结果与固定算量分开报告。模型、源码和采用决定均在公开验收前冻结。

v016/v033 新增固定 LP 工作量三方法对照、1/2/4/8/16 LP 前缀监督及初值限额、后续按计划预算预测。12 题双种子的等实际工作量比较支持拓扑搜索，但未证明现有 Actor 的额外收益。预算模型修正了监督预算口径，尚未改善独立验证排序，保留为实验入口。[结果与复现](experiments/versions/v016_work_control/RESULTS.md)

v020 reference-only 图 PPO 从不使用 GroupFlow 的目标参考布局合法扰动开始，Actor 从纯 reference v004 权重显式迁移，不加载 GroupFlow 后置质量树。三更新开发预训练后的 P0B 中，搜索图 18/18 改变、最终成本 12/18 改变；Actor 相对无 Actor 仍回退 0.348%，oracle 比 Actor 好 2.267%，当前检查点不采用扩训。[设计](experiments/versions/v020_reference_graph_ppo/DESIGN.md) · [P0 结果](experiments/versions/v020_reference_graph_ppo/RESULTS.md)

P0C 进一步隔离 raw 覆盖与 Actor 控制权：coverage raw 使用 16×1-LP 错评再 4×2-LP 复核，strong Actor 将孩子 4/8、父节点 1/2、frontier 32/128 和两个入围名额纳入策略。18 个等 LP 配对中 coverage raw 回退 0.048%，strong Actor 回退 2.740%，coverage+strong Actor 回退 6.114%；均不采用。[设计](experiments/versions/v021_coverage_graph_ppo/DESIGN.md) · [P0C 结果](experiments/versions/v021_coverage_graph_ppo/RESULTS.md)

v022 将 Actor 输入扩为 45 维，增加菜单 raw 排名、相对成本、深度、guided-swap 和候选绝对软约束；训练目标改为相对同图无 Actor raw 前沿的边际收益。12 次更新、24 个训练图中仅 1 个非零奖励，新增参数虽更新但 P0D 新旧 Actor 搜索图 0/18 改变、成本完全相同，因此不采用。[设计](experiments/versions/v022_structural_actor_ppo/DESIGN.md) · [P0D 结果](experiments/versions/v022_structural_actor_ppo/RESULTS.md)

v023 用真实 post-sizing 候选成本训练 pairwise/listwise Actor。pairwise 在内部菜单验证达到 75% pairwise accuracy，P0E 相对 raw 为 3 胜 / 15 平 / 0 负，但改善全部来自一道 40 模块题，官方加权仅改善 0.0067%；listwise 在大规模题回退，PPO 微调奖励全为零。pairwise 保留为研究候选，不替换默认 raw。[设计](experiments/versions/v023_rank_supervised_actor_ppo/DESIGN.md) · [P0E 结果](experiments/versions/v023_rank_supervised_actor_ppo/RESULTS.md)

v024 将监督单位扩展为同一原始题的全部已评价候选。跨菜单排序在同题24候选上把加权 top-1 regret 从0.010536降到0.005903，并达到约79% pairwise accuracy；但 P0F 中独立跨菜单入围退化为 raw，混合入围退化为局部 pairwise，说明当前每题两个菜单的标签没有泛化到完整搜索缓存。[设计](experiments/versions/v024_cross_menu_ranker/DESIGN.md) · [P0F 结果](experiments/versions/v024_cross_menu_ranker/RESULTS.md)

v025 对 PPO 熵正则做 0/0.001/0.01/0.03 消融。四种设置都轻微降低监督排序指标，并在 P0E 中完全退化为 raw；entropy=0 同样回退，说明问题不是熵强度，而是零末端奖励下的 PPO 微调本身破坏监督策略。当前不再在该监督 Actor 上执行末端 PPO。[设计](experiments/versions/v025_entropy_ablation/DESIGN.md) · [结果](experiments/versions/v025_entropy_ablation/RESULTS.md)

v026 比较局部 pairwise Actor 的 1/2/3 个最终入围名额。1 和 2 个名额在18个配对中完全相同，3个名额在80模块题回退并把加权成本升到1.828844；说明收益不是被单个入围名额截断，继续增加 Actor 名额无益。[设计](experiments/versions/v026_local_multislot_actor/DESIGN.md) · [P0G 结果](experiments/versions/v026_local_multislot_actor/RESULTS.md)

v027 将监督覆盖扩到每题六个跨深度父菜单，并与浅层标签合并训练。离线 top-1 regret 降到 0.014993、pairwise accuracy 达到 81.29%，但 P0H 中深层跨菜单模型仍与 raw 完全相同；因此当前瓶颈不是继续增加同类排序标签。[设计](experiments/versions/v027_deep_rank_supervision/DESIGN.md) · [P0H 结果](experiments/versions/v027_deep_rank_supervision/RESULTS.md)

v028 固定 raw 搜索图，对 32 个 raw/Actor/深度/分位混合候选做实际精评。18 个配对中只有 2 个题存在 raw 前六之外的赢家，均为 60 模块题的同一类第 49 位候选；sampled oracle 加权 Cost 为 1.823868，raw 为 1.824128，说明覆盖缺口存在但很稀疏。[设计](experiments/versions/v028_cache_oracle/DESIGN.md) · [P0I 结果](experiments/versions/v028_cache_oracle/RESULTS.md)

v029 从完整 raw 缓存采集分位尾部标签，保留全缓存 raw 排名，并比较硬负样本 pairwise、显式恢复评分、双尾部门额及校准门控。原验证采样中显式恢复评分取得 3 胜 / 15 平 / 0 负和 0.0780% 加权改善，但换种子及新 36 配对不能稳定复现，门控也未保留真正收益。尾部监督保留为研究入口，不替换 raw。[设计](experiments/versions/v029_tail_supervision/DESIGN.md) · [P0J 结果](experiments/versions/v029_tail_supervision/RESULTS.md)

v030 在每例实际 28 LP 下比较 raw 优先图搜索、reference Actor 控制、随机拓扑搜索和纯尺寸优化。raw 优先图搜索加权 Cost 为 1.824128；Actor 为 1.874103，随机拓扑为 2.010483，纯尺寸为 2.214215。随机拓扑保留相同候选生成器和最终 raw 前六规则，仍然显著回退，说明当前 raw 优先级搜索控制有效；Actor 和纯尺寸都不应替代该控制。[设计](experiments/versions/v030_control_baselines/DESIGN.md) · [P0K 结果](experiments/versions/v030_control_baselines/RESULTS.md)

v031 保持 28 LP 和 256 快评分，比较多父节点扩展与 `8x1-LP + 4x4-LP` 粗筛精评。多父节点为 3 胜 / 3 平 / 12 负，粗筛为 0 胜 / 12 平 / 6 负，均不采用。论文式局部搜索需要可靠候选价值来选择邻居；均匀拆分支会削弱当前 raw beam。[设计](experiments/versions/v031_balanced_search/DESIGN.md) · [P0L 结果](experiments/versions/v031_balanced_search/RESULTS.md)

v032 参考 GoodFloorplan 类局部搜索与 Generalizable CBL floorplanner，使用 full-cache raw 排名、Actor 分数、搜索上下文及交互特征训练上下文神经候选排序器。离线 top-6 recall 从45.83%升到58.33%；两个神经名额在原验证取得6胜/9平/3负、加权 Cost 1.819160，但新36配对仍有3次回退。保留为候选恢复研究入口，不替换 raw。[设计](experiments/versions/v032_context_ranker/DESIGN.md) · [论文映射](experiments/versions/v032_context_ranker/REFERENCE_NOTES.md) · [P0M 结果](experiments/versions/v032_context_ranker/RESULTS.md)

v033 实现论文式连续局部搜索轨迹与 replay candidate-Q。初版训练12条轨迹/48个转移；扩展版加入每题3个参考扰动和16候选菜单，合并训练120个转移、验证72个转移。Q 平均即时奖励从行为策略2.834提升到3.795，低于oracle5.819；P0N 中 Q 最终名额和受限Q均为0胜/18平/0负，Q自动接管孩子/frontier仍有9次回退。受限Q保持raw安全边界但尚未产生增益。[设计](experiments/versions/v033_replay_q/DESIGN.md) · [P0N 结果](experiments/versions/v033_replay_q/RESULTS.md)

v034 在与旧GroupFlow报告相同的24个内部验证初值上做同集同种子比较。GroupFlow基线复现为5.082787；固定拓扑28LP为4.812173，raw拓扑搜索28LP为4.609808，受限Q为4.609812。拓扑搜索相对GroupFlow降低9.306%，23胜1负，24/24硬合法。入口支持`--per-scale 8`扩大到48例。[设计](experiments/versions/v034_groupflow_scale/DESIGN.md) · [P0O 结果](experiments/versions/v034_groupflow_scale/RESULTS.md)

v035 从GroupFlow合法初值做无目标随机合法ECBL游走。16步随机起点搜索后Cost为5.333637，64步为6.651185，均差于GroupFlow起点搜索4.609808；但搜索相对随机自身初值分别改善24/24和23/24。完全从零均匀随机布局受固定锚点和ECBL可表示性限制，因此本版测的是远离参考盆地的随机合法局部起点。[设计](experiments/versions/v035_random_start/DESIGN.md) · [P0P 结果](experiments/versions/v035_random_start/RESULTS.md)

v036 按 GoodFloorplan/Hybrid RL+GA 实现长程单路径 accept/reject，并提供 raw、Q阈值和 raw安全门三种分支。24例中 raw为4.375104、Q门为4.429459，均好于旧256快评分beam 4.609808；48例中 raw/Q门为4.665097/4.664852，旧beam为4.880946。但同为1024快评分的beam为4.669277，长游走相对它只低0.09%且逐例23胜/2平/23负；同为256快评分的64×4长游走回退1.47%。因此本版不替换默认搜索，确认候选宽度比继续增加单路径深度更重要。[设计](experiments/versions/v036_local_walk/DESIGN.md) · [论文映射](experiments/versions/v036_local_walk/REFERENCE_NOTES.md) · [P0Q 结果](experiments/versions/v036_local_walk/RESULTS.md)

v037 在独立种子、24个reference-perturbation validation初值上比较256/512/1024快评分raw beam，全程不使用GroupFlow。三组加权Cost为1.698888/1.655249/1.649633，1024相对256改善2.899%，14胜/9平/1负，且每例实际LP均为28。结果支持扩大快候选覆盖；公开入口的实际10秒时限仍需单独审计，因此本版只固定预算曲线，不直接改默认预算。[设计](experiments/versions/v037_fast_budget/DESIGN.md) · [P0R 结果](experiments/versions/v037_fast_budget/RESULTS.md)

v038 使用最新图PPO和数据质量模型的公开refiner，在真实10秒预算下比较512/1024/4096 fast cap。两个独立种子共48例，24/24可行；主种子加权Cost为1.538391/1.495607/1.542405，4096未优于512。合并512/1024为1.563732/1.541882，但普通平均1.477252/1.478394、逐例2胜/40平/6负，收益由少数大规模题主导。因此保持公开默认cap不变，下一步优先调整screening与sizing时间分配。[设计](experiments/versions/v038_time_budget/DESIGN.md) · [P0S 结果](experiments/versions/v038_time_budget/RESULTS.md)

v039 按 Learn-to-Floorplan/GoodFloorplan/Generalizable CBL/Hybrid RL+GA 的线索重建 RL 角色：加入全局 ECBL swap/relocate、67维关系动作特征、3模型 ensemble Q、future-raw 与真实 post-sizing 两种标签，并提供 stock raw 保底 portfolio。三轮独立内部验证共36例、每例40 LP；`stock + global/Q` 相对 stock raw 为3胜/30平/3负，加权Cost 1.347888→1.347497、普通均值1.512986→1.510709，但使用768而非512 fast score，收益集中在少数60/80模块题。未达到采用门槛，保留为研究入口。[设计](experiments/versions/v039_relational_lookahead/DESIGN.md) · [论文映射](experiments/versions/v039_relational_lookahead/REFERENCE_NOTES.md) · [P0T 结果](experiments/versions/v039_relational_lookahead/RESULTS.md)

v040 实现 HyperGCN + seeded ECBL GA + 多步 clipped PPO：block/net/Grouping/MIB 构造超图，GA 做 crossover/mutation/aging，GNN Actor-Critic 在 raw 前五邻居内做多步精修，并把 RL 结果作为独立 archive 注入。两套独立内部验证共12例，GA+RL 相对 GA raw 为3胜/9平/0负，说明 RL 局部精修已有可归因增量；但 GA+RL 相对 stock raw 仍为4胜/5平/3负，整体未替换默认入口。[设计](experiments/versions/v040_hypergraph_ga_rl/DESIGN.md) · [论文映射](experiments/versions/v040_hypergraph_ga_rl/REFERENCE_NOTES.md) · [P0U 结果](experiments/versions/v040_hypergraph_ga_rl/RESULTS.md)

v041 将 ECBL crossover 从“只重组S”升级为完整 `(block,L,T)` record 重组和缺失/重复 block 修复，并从v040策略继续扩大PPO训练到12题、96条episode。semantic crossover使GA raw加权Cost从2.246332降到2.229101（约0.77%）；但扩训策略的RL archive只有1胜/11平，低于父策略的2胜/10平，故semantic crossover保留、扩训权重不采用。GA+RL整体仍落后stock raw。[设计](experiments/versions/v041_semantic_ga_ppo/DESIGN.md) · [结果](experiments/versions/v041_semantic_ga_ppo/RESULTS.md) · [VALIDATION](experiments/versions/v041_semantic_ga_ppo/VALIDATION.json)

v042 按论文动作和奖励重做 RL：state来自GA child，动作为二元accept/reject，episode终局奖励来自真实4-LP sizing后成本，RL精修child可进入GA population。训练得到5正/11零/8负真实终局奖励，但P0V中阈值0.5和0均与GA raw六题全平，未发现新的最终赢家。该版保留为论文式动作/奖励基线和负结果，不替换默认入口。[设计](experiments/versions/v042_sizing_aware_accept_reject/DESIGN.md) · [结果](experiments/versions/v042_sizing_aware_accept_reject/RESULTS.md) · [论文差异](experiments/versions/v042_sizing_aware_accept_reject/REFERENCE_NOTES.md)

v043 补齐 refinement 路线剩下的状态、动作和 GA 接入差异：每个真实 block 加入 CBL 顺序/方向/覆盖/墙/虚假房间特征，对当前完整合法 ECBL 邻域做有界 query-key attention，并把真实 4-LP sizing 终局奖励与 raw listwise 辅助损失结合。训练得到6正/16零/2负；P0W 的 GA+RL 相对 GA raw 为1胜/4平/1负，但在相同 raw 预算下 matched GA 在3题更好，因此只保留为研究实现，不替换默认入口。本版明确不做逐块顺序构造，因为输入始终是完整合法布局。[设计](experiments/versions/v043_action_attention_refinement/DESIGN.md) · [结果](experiments/versions/v043_action_attention_refinement/RESULTS.md) · [论文差异](experiments/versions/v043_action_attention_refinement/REFERENCE_NOTES.md)

v044 针对 finalist 选择补真实 sizing 监督：24个内部训练题采集336条局部菜单标签和288条 archive 标签，按 raw 前12训练288行；冻结 v043 HyperGCN/CBL backbone，训练 residual sizing correction head，推理保留3个 raw 安全 finalist，再从尚未入选的 raw 前12中补3个。训练集 top-1/top-3 为0.667/0.75，但 P0X 相对 action-only RL 六题全平，相对 matched GA 仍为0胜/2平/4负；扩大标签、窗口对齐和 residual 都没有改变最终赢家，因此保留为研究版本，不替换默认入口。[设计](experiments/versions/v044_finalist_selector/DESIGN.md) · [结果](experiments/versions/v044_finalist_selector/RESULTS.md) · [论文差异](experiments/versions/v044_finalist_selector/REFERENCE_NOTES.md)

v045 直接优化 action RL 产生的 archive 分布：从每个 GA child 生成一条 deterministic raw-improvement 轨迹和一条允许一次 raw 回退的 stochastic 轨迹，所有节点进入 archive，但不改写 GA population。两套内部种子的 archive-only P0Y 相对单路径 action RL 都是1胜/5平/0负；第一种子加权 Cost 1.366465→1.344320。population injection 在第二种子出现负例，因此推荐 archive-only，但不替换默认入口。[设计](experiments/versions/v045_diverse_archive/DESIGN.md) · [结果](experiments/versions/v045_diverse_archive/RESULTS.md)

v046 在 diverse archive 上加入真实4-LP sizing probe，并复用 probe 结果作为 finalist，所有 probe 计入同一28 LP预算。P0Z 中 probe加权Cost为1.366392，diverse archive为1.358490，probe相对diverse为1胜/4平/1负；原因是 probe 只测 raw best，没有改变后续扩展方向，还占用了一个 finalist 名额。因此保留为预算会计和 probe 缓存的实验入口，推荐仍是v045 archive-only。[设计](experiments/versions/v046_sizing_probe_archive/DESIGN.md) · [结果](experiments/versions/v046_sizing_probe_archive/RESULTS.md)

v047 把 action policy改成 GA offspring proposal generator：RL提出的合法ECBL子代直接参与GA population选择，proposal菜单缓存并摊销到后续子代，raw安全门防止坏提案。P0AA 最新加权Cost为1.370184，matched GA为1.366268，逐例3胜/1平/2负但普通均值更差；因此接入成功但未超过传统GA，不替换v045 archive-only和默认入口。[设计](experiments/versions/v047_rl_proposal_ga/DESIGN.md) · [结果](experiments/versions/v047_rl_proposal_ga/RESULTS.md)

v048 从部署使用的 GroupFlow 合法初值开始，先尝试固定 room LP，再用拟合 Q 决定下一次搜索边界、分组、线长、压紧、形变或交换邻域。72 个内部验证实例上，较旧 raw 搜索改善 7.63%，较同几何的一步模型改善 2.33%。与在线自适应的加权差为 0.09%，两组方向相反。[搜索协议 v5](../../docs/RL_SEARCH_V5.md) · [结果和复现](experiments/versions/v048_operator_q/RESULTS.md)

v049 从冻结 v020 的合法初值训练单轴动作 Q。36 题内部验证同初值对照中，四次固定顺序 LP 改善 0.0033%，多步 Q 弱于同预算固定顺序。v050 在物理接触面联合重插入模块，覆盖需要改变相对顺序的贴边与分组残差。接到 v039 后，两组内部验证的加权 Cost 分别降低 0.518% 和 0.589%，合计 60/60 硬合法。[搜索协议 v6](../../docs/RL_SEARCH_V6.md) · [单轴结果](experiments/versions/v049_axis_slack_q/RESULTS.md) · [接触修复结果](experiments/versions/v050_residual_contacts/RESULTS.md)

v051 从当前部署使用的 v048 operator-Q 权继续微调，而不是使用早期 `v004_reference.npz`。训练在 24 个 v020 合法起点上采集 3,332 个六邻域转移；两组独立内部验证共 48 题，相对 v048 父模型的加权 Cost 改善 0.0076%，11 胜 / 34 平 / 3 负，48/48 硬合法。收益集中在少数题，尚不替换 v048 + v050 默认入口。[微调设计](experiments/versions/v051_v020_operator_q_finetune/DESIGN.md) · [内部结果](experiments/versions/v051_v020_operator_q_finetune/RESULTS.md)

v052 直接比较“最终几何器”：在 Transformer 合法化后的相同输入上，v020 QP + shape neighborhood（A）对 v048+v050（B）为 20 胜 / 2 平 / 2 负；把 A 预算压到近等时后仍为 20 胜 / 2 平 / 2 负且质量约优 2.4%。快速 ECBL 拓扑筛选后的 A 同样显著优于 B，但 topology+A 相对 direct+A 的收益区间跨零，当前拓扑代理还不能稳定带来增量。[设计](experiments/versions/v052_legalize_topology_geometry_ab/DESIGN.md) · [结果](experiments/versions/v052_legalize_topology_geometry_ab/RESULTS.md)

v053 自建拓扑 MLP 的对照失败：以 A Cost 为标签后，强制 top-1 在冻结 holdout 上仍回退约 0.50%，说明小数据下重新定义网络没有必要。[失败结果](experiments/versions/v053_topology_a_ranker/RESULTS.md)

v054 改为完整复用 v032 `ContextRanker`、45 维 Actor 上下文、raw 冲突加权、pairwise + listwise 和 raw 安全槽，只把标签替换为 A 最终 Cost。拓扑候选采用预 v020 固定工作量最佳的 1024 fast-score raw beam，并选 `raw4 + context2`。冻结 holdout 为 12 胜 / 9 平 / 0 负，加权 Cost `1.206616 → 1.202222`，改善约 0.364%，优于 context1 并接近 oracle。[设计与复用关系](experiments/versions/v054_context_a_ranker/DESIGN.md) · [结果](experiments/versions/v054_context_a_ranker/RESULTS.md)

v055 从冻结 Transformer 的合法化输出采集真实拓扑展开转移。学习动作决定下一类前沿节点，奖励来自部署规则选出的 A 后布局。训练 48 题、223 条转移，实际覆盖 raw 优先和浅层优先。[协议 v7](../../docs/RL_SEARCH_V7.md) · [设计](experiments/versions/v055_topology_a_q/DESIGN.md) · [结果](experiments/versions/v055_topology_a_q/RESULTS.md)

v056 在 96 道合法化起点上离线穷尽两个动作的四步路径，以实际 A 后 Cost 训练浅层相对 raw 的终局优势。事后看完两类路径在训练题上的最好加权收益为 0.0025%。独立 48 题上，新版解除门槛也与 raw 全平，旧 Q 输两题。部署校准选择全程 raw。[设计](experiments/versions/v056_topology_rollout_q/DESIGN.md) · [结果](experiments/versions/v056_topology_rollout_q/RESULTS.md)

v057 在固定时间上限下首次计时，发现晚返回的形状调用丢弃了先前及时完成的改进。修正后的 v058 使用同题完整 A 的实际耗时，逐轮保存几何改进。48 道配对题上，单候选与三候选的加权 Cost 分别比直接完整 A 高 1.29% 和 4.43%。[截止时间诊断](experiments/versions/v057_shared_geometry_budget/RESULTS.md) · [按题匹配实耗](experiments/versions/v058_measured_geometry_budget/RESULTS.md)

v059 在完整 A 的预算内，从合法化起点试贴边和分组接触修复，采集 288 道训练题及 96 道内部验证题。后者 10 题可生成候选，两步相比一步的事后增益为 0.0273%。v060 在三个拟合样本量下比较 23 参数岭回归和 193 参数 MLP，校准后六组在验证集的 Cost 都高于同菜单贪心。[动作上限](experiments/versions/v059_contact_a_oracle/RESULTS.md) · [学习曲线](experiments/versions/v060_contact_a_ranker/RESULTS.md)

v061 撤掉拓扑和几何的时间限额，在 48 道同起点题上比较直接 A、只解码、112 与 1024 快评后的完整 A。1024 快评前五实用择优降低 Cost 0.0024%，事后真值择优降低 0.0121%。v062 在 12 道大规模原题上扩大到十六个入围，实用择优改善 0.0240%。[完整 A 对照](experiments/versions/v061_uncapped_topology/RESULTS.md) · [扩大入围](experiments/versions/v062_wide_uncapped_topology/RESULTS.md)

v063 将 v061、v062 与两版多步 Q 共用几何缓存，通过 v047 评测官方公开 100 题。前五、前十六保护选择比直接 A 降低 0.1724%、0.2199%，四步 raw 降低 0.1628%。[设计](experiments/versions/v063_public_uncapped_topology/DESIGN.md) · [官方百题](../initial_placement/experiments/versions/v047_public_uncapped_topology/RESULTS.md)

v064 的同算量软约束补位相对 raw 前三为 1 胜 47 平，内部加权 Cost 降低 0.00532%。12 道全缓存诊断题中，有 4 题的两套入围都漏过可通过原保护规则的更好候选。[结果](experiments/versions/v064_four_step_shortlist/RESULTS.md)

v065 从 24 道内部训练题收集 368 个候选标签，用线性模型为第三个 A 名额排序。独立 48 题上与 raw 同为 183 次 A，加权 Cost 从 1.186398 降至 1.186283，软约束补位为 1.186261。[训练与独立验证](experiments/versions/v065_four_step_a_ranker/RESULTS.md)

v066 将训练集扩到 24、48、72 题，分别拟合线性和增加 64 个非线性特征的版本。新 48 道内部验证题上，6 组排序均使用 174 次 A，最低加权 Cost 为 1.175994259，来自 24 题线性版。[数据量与容量结果](experiments/versions/v066_ranker_scale/RESULTS.md)

原单路径状态、预算与输出遵循[v3 搜索协议](../../docs/RL_SEARCH_V3.md)，新图搜索遵循[v4](../../docs/RL_SEARCH_V4.md)，位置 LP 遵循[v2 几何协议](../../docs/RL_HANDOFF_V2.md)。原有九维 MLP 的接口见后文。

现有 PPO 的瓶颈、固定拓扑与随机策略对照，以及后续改进的验收顺序见 [2026-11-23 诊断](../../docs/PPO_DIAGNOSIS_20261123.md)。

## 运行与结果

使用新版观测时显式导入 `SoftObservationRefiner`，加载 v010 训练得到的 ecbl_ppo/v2 检查点。原 `TopologyRefiner` 保留归档的 v003 行为。

```python
from project.ml.layout_refinement.search import SoftObservationRefiner

refiner = SoftObservationRefiner.from_checkpoint(checkpoint_path)
result = refiner.refine(problem, initial, budget)
```

使用新拓扑快筛时，显式采用 v4 预算与接口；其计数与原单路径 SearchBudget 不混用：

```python
from project.ml.layout_refinement.search import GuidedTopologyRefiner, GuidedSearchBudget

refiner = GuidedTopologyRefiner.from_checkpoint(checkpoint_path)
result = refiner.refine(problem, initial, GuidedSearchBudget(max_seconds=10))
```

统一质量目标和优化后预测使用独立接口，不能将返回的预测参考成本当成读取真实参考后的官方分：

```python
from project.ml.layout_refinement.search import CalibratedTopologyRefiner, CalibratedSearchConfig, GuidedSearchBudget

refiner = CalibratedTopologyRefiner.from_checkpoints(
    actor_path, reference_model_path, config=CalibratedSearchConfig(use_prediction=False))
result = refiner.refine(problem, initial, GuidedSearchBudget(max_seconds=10))
```

搜索后才预测入围候选时，显式使用 `DeferredQualityRefiner.from_checkpoints(actor_path, reference_model_path, forest_model_path)`。原始前沿与初始保底保持，预测不进入原始状态观测或最终实际评分。

正式训练用 FloorSet-Lite 参考布局继续预训练，再用 GroupFlow 初值微调。[运行命令](experiments/versions/v005_groupflow_training/DESIGN.md) · [训练和内部验证结果](experiments/versions/v005_groupflow_training/RESULTS.md)

在 `floorset-project` 根目录的 PowerShell 运行这一行，可用已下载的 FloorSet-Lite 分片完成短预训练和合成布局检查。

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 project/scripts/run_ppo.py pretrain
```

终端最后一行给出本次的 `summary.md` 路径。结果汇总本机完成的训练步数和三个合成布局的推理检查。先看「布局」是否合法，再看「初值 → 推理代理代价」，右边较低表示改进。「逐步 → 轮末 LP 次数」对比两种评分调度的调用量。每次运行创建一个新的结果目录。

演示时可将 `pretrain` 换为 `demo`，用合成数据跑一遍。当前 v020 分布微调应使用 `operator-q` 模式：它从已选 v048 operator-Q 权重继续训练，并在固定内部验证集上输出 v020、父策略与微调策略的合法数及加权 Cost。`floorset` 保留为早期 ECBL PPO 的“参考预训练后再用 v020 初值微调”流程，其父权重是 `v004_reference.npz`，不能代表后续布局改进。两种模式都要求几何评分依赖 SciPy 1.11.4 或更新版。

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 project/scripts/run_ppo.py operator-q
```

[环境与分阶段用法](#floorset-lite-预训练与微调)

## 文件介绍

| 文件 | 职责 |
|---|---|
| [DESIGN.md（reference graph）](experiments/versions/v020_reference_graph_ppo/DESIGN.md) | 无 GroupFlow 的参考布局扰动、Actor 迁移和图 PPO 训练协议 |
| [train.py（reference graph）](experiments/versions/v020_reference_graph_ppo/train.py) | 最新图排序 PPO 的 reference-only 预训练入口 |
| [cases.py（reference graph）](experiments/versions/v020_reference_graph_ppo/cases.py) | 训练/内部验证参考布局读取、合法扰动与源指纹 |
| [runtime.py（reference graph）](experiments/versions/v020_reference_graph_ppo/runtime.py) | v1 到 v2 策略迁移、无后置图环境、拓扑定种子与官方 R=1 审计 |
| [audit_p0.py（reference graph）](experiments/versions/v020_reference_graph_ppo/audit_p0.py) | P0A 候选/动作 oracle 和 P0B 多搜索种子配对审计 |
| [RESULTS.md（reference graph）](experiments/versions/v020_reference_graph_ppo/RESULTS.md) | 三更新预训练的 P0A/P0B 结果、限制和继续训练门槛 |
| [VALIDATION.json（reference graph）](experiments/versions/v020_reference_graph_ppo/VALIDATION.json) | 契约、回归和 P0B 采用状态 |
| [DESIGN.md（coverage graph）](experiments/versions/v021_coverage_graph_ppo/DESIGN.md) | coverage raw、strong Actor、等 LP P0C 协议 |
| [coverage.py（coverage graph）](experiments/versions/v021_coverage_graph_ppo/coverage.py) | 多样几何窗口和强化父/孩子/frontier 控制 |
| [audit_p0c.py（coverage graph）](experiments/versions/v021_coverage_graph_ppo/audit_p0c.py) | stock/coverage 与无/强 Actor 四方法固定 LP 对照 |
| [RESULTS.md（coverage graph）](experiments/versions/v021_coverage_graph_ppo/RESULTS.md) | P0C 回退结果及原始选择/学习瓶颈分析 |
| [VALIDATION.json（coverage graph）](experiments/versions/v021_coverage_graph_ppo/VALIDATION.json) | P0C 固定工作量、测试和未采用状态 |
| [DESIGN.md（structural Actor）](experiments/versions/v022_structural_actor_ppo/DESIGN.md) | 45维结构观测与raw边际奖励的P0D协议 |
| [observation.py（structural Actor）](experiments/versions/v022_structural_actor_ppo/observation.py) | v2到v3权重迁移、菜单结构特征和边际奖励 |
| [guide.py（structural Actor）](experiments/versions/v022_structural_actor_ppo/guide.py) | 保持原控制强度的v3图搜索和raw保底 |
| [train.py（structural Actor）](experiments/versions/v022_structural_actor_ppo/train.py) | 以同图raw前沿为奖励基线的v3训练入口 |
| [audit_p0d.py（structural Actor）](experiments/versions/v022_structural_actor_ppo/audit_p0d.py) | raw、旧Actor、新Actor固定LP对照 |
| [RESULTS.md（structural Actor）](experiments/versions/v022_structural_actor_ppo/RESULTS.md) | 稀疏奖励、P0D无策略差异和限制 |
| [VALIDATION.json（structural Actor）](experiments/versions/v022_structural_actor_ppo/VALIDATION.json) | v3观测、训练目标和P0D未采用状态 |
| [DESIGN.md（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/DESIGN.md) | 真实post-sizing pairwise/listwise监督与P0E协议 |
| [labels.py（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/labels.py) | 参考扰动菜单、候选分层选择和真实精评标签 |
| [collect.py（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/collect.py) | 训练/内部验证菜单标签采集 |
| [ranking.py（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/ranking.py) | pairwise/listwise梯度、Actor-only更新及排序指标 |
| [train_ranker.py（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/train_ranker.py) | 按内部验证菜单选择排序检查点 |
| [finetune_ppo.py（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/finetune_ppo.py) | 监督Actor后的raw边际PPO微调 |
| [audit_p0e.py（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/audit_p0e.py) | raw、旧Actor、监督Actor和监督后PPO固定LP对照 |
| [RESULTS.md（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/RESULTS.md) | 排序验证、P0E小规模收益和大规模回退 |
| [VALIDATION.json（rank-supervised Actor）](experiments/versions/v023_rank_supervised_actor_ppo/VALIDATION.json) | 标签规模、排序指标和pairwise研究候选状态 |
| [DESIGN.md（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/DESIGN.md) | 同题跨菜单质量排序、全局入围和P0F协议 |
| [cross_ranking.py（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/cross_ranking.py) | 跨菜单标签合并、训练和排序指标 |
| [train_cross.py（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/train_cross.py) | 跨菜单pairwise/listwise训练入口 |
| [environment.py（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/environment.py) | 为搜索节点绑定45维候选特征 |
| [guide.py（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/guide.py) | 全局Actor score入围和raw/local/cross混合选择 |
| [audit_p0f.py（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/audit_p0f.py) | raw、局部、跨菜单1/2名额及混合入围固定LP对照 |
| [RESULTS.md（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/RESULTS.md) | 离线排序改善和P0F无闭环收益 |
| [VALIDATION.json（cross-menu ranker）](experiments/versions/v024_cross_menu_ranker/VALIDATION.json) | 跨菜单指标、P0F和未采用状态 |
| [DESIGN.md（entropy ablation）](experiments/versions/v025_entropy_ablation/DESIGN.md) | PPO熵系数、排序指标和固定LP消融协议 |
| [audit_entropy.py（entropy ablation）](experiments/versions/v025_entropy_ablation/audit_entropy.py) | 菜单排序、策略熵和最终布局的联合审计 |
| [RESULTS.md（entropy ablation）](experiments/versions/v025_entropy_ablation/RESULTS.md) | entropy=0仍回退及PPO微调破坏监督策略 |
| [VALIDATION.json（entropy ablation）](experiments/versions/v025_entropy_ablation/VALIDATION.json) | 四档熵、训练统计和P0E采用状态 |
| [DESIGN.md（multi-slot Actor）](experiments/versions/v026_local_multislot_actor/DESIGN.md) | 1/2/3个Actor最终入围名额的固定LP协议 |
| [guide.py（multi-slot Actor）](experiments/versions/v026_local_multislot_actor/guide.py) | raw/Actor精评名额重分配 |
| [audit_p0g.py（multi-slot Actor）](experiments/versions/v026_local_multislot_actor/audit_p0g.py) | raw与1/2/3 Actor名额对照 |
| [RESULTS.md（multi-slot Actor）](experiments/versions/v026_local_multislot_actor/RESULTS.md) | 2名额冗余和3名额回退 |
| [VALIDATION.json（multi-slot Actor）](experiments/versions/v026_local_multislot_actor/VALIDATION.json) | 固定工作量、P0G和未采用状态 |
| [DESIGN.md（deep rank）](experiments/versions/v027_deep_rank_supervision/DESIGN.md) | 六个跨深度父菜单、标签合并和P0H协议 |
| [deep_labels.py（deep rank）](experiments/versions/v027_deep_rank_supervision/deep_labels.py) | 多父节点选择、深度/来源覆盖和真实精评 |
| [collect_deep.py（deep rank）](experiments/versions/v027_deep_rank_supervision/collect_deep.py) | 训练/验证深层跨菜单标签采集 |
| [train_deep.py（deep rank）](experiments/versions/v027_deep_rank_supervision/train_deep.py) | 浅层与深层标签合并的跨菜单排序训练 |
| [audit_p0h.py（deep rank）](experiments/versions/v027_deep_rank_supervision/audit_p0h.py) | raw、局部、浅层跨菜单、深层跨菜单及混合入围 |
| [DESIGN.md（cache oracle）](experiments/versions/v028_cache_oracle/DESIGN.md) | 完整搜索缓存的混合采样覆盖协议 |
| [basket.py（cache oracle）](experiments/versions/v028_cache_oracle/basket.py) | raw/Actor/来源/深度/分位确定性入篮 |
| [audit_p0i.py（cache oracle）](experiments/versions/v028_cache_oracle/audit_p0i.py) | 固定搜索图的32候选sampled oracle审计 |
| [DESIGN.md（tail supervision）](experiments/versions/v029_tail_supervision/DESIGN.md) | 全缓存尾部分位、硬负样本、恢复评分和门控协议 |
| [tail_data.py（tail supervision）](experiments/versions/v029_tail_supervision/tail_data.py) | 完整raw缓存候选与真实post-sizing标签 |
| [collect_tail.py（tail supervision）](experiments/versions/v029_tail_supervision/collect_tail.py) | 训练/验证尾部监督采集入口 |
| [tail_ranking.py（tail supervision）](experiments/versions/v029_tail_supervision/tail_ranking.py) | 全缓存raw排名保留、硬负样本pairwise和指标 |
| [train_tail.py（tail supervision）](experiments/versions/v029_tail_supervision/train_tail.py) | 硬负样本Actor训练与检查点选择 |
| [tail_value.py（tail supervision）](experiments/versions/v029_tail_supervision/tail_value.py) | 显式raw排名恢复评分与校准分类器 |
| [train_tail_value.py（tail supervision）](experiments/versions/v029_tail_supervision/train_tail_value.py) | 尾部恢复评分训练和验证 |
| [train_tail_classifier.py（tail supervision）](experiments/versions/v029_tail_supervision/train_tail_classifier.py) | 恢复概率分类及阈值校准 |
| [guide.py（tail supervision）](experiments/versions/v029_tail_supervision/guide.py) | 尾部Actor、恢复评分、双部门与门控入围 |
| [audit_p0j.py（tail supervision）](experiments/versions/v029_tail_supervision/audit_p0j.py) | raw、直接Actor及四种尾部恢复固定LP审计 |
| [RESULTS.md（tail supervision）](experiments/versions/v029_tail_supervision/RESULTS.md) | 原验证正收益、换种子和新采样不可复现 |
| [VALIDATION.json（tail supervision）](experiments/versions/v029_tail_supervision/VALIDATION.json) | 数据、离线指标、P0J和未采用状态 |
| [DESIGN.md（control baselines）](experiments/versions/v030_control_baselines/DESIGN.md) | 等实际LP的优先、随机拓扑与纯尺寸控制协议 |
| [audit_p0k.py（control baselines）](experiments/versions/v030_control_baselines/audit_p0k.py) | 28 LP优先图搜索、随机拓扑和固定拓扑尺寸对照 |
| [RESULTS.md（control baselines）](experiments/versions/v030_control_baselines/RESULTS.md) | 优先搜索有效及Actor/纯尺寸/随机控制结果 |
| [VALIDATION.json（control baselines）](experiments/versions/v030_control_baselines/VALIDATION.json) | 等LP配置、控制组结果和源码状态 |
| [DESIGN.md（balanced search）](experiments/versions/v031_balanced_search/DESIGN.md) | 等预算多父节点与粗筛精评协议 |
| [search.py（balanced search）](experiments/versions/v031_balanced_search/search.py) | 父/子结构代表、多父节点rollout和分层候选 |
| [audit_p0l.py（balanced search）](experiments/versions/v031_balanced_search/audit_p0l.py) | current、diverse和粗筛精评固定28LP审计 |
| [RESULTS.md（balanced search）](experiments/versions/v031_balanced_search/RESULTS.md) | 多分支和粗筛均未超过raw |
| [VALIDATION.json（balanced search）](experiments/versions/v031_balanced_search/VALIDATION.json) | P0L指标、LP和未采用状态 |
| [DESIGN.md（context ranker）](experiments/versions/v032_context_ranker/DESIGN.md) | 上下文神经候选排序、单/双名额和P0M协议 |
| [REFERENCE_NOTES.md（context ranker）](experiments/versions/v032_context_ranker/REFERENCE_NOTES.md) | GoodFloorplan与Generalizable CBL方法的RL设计映射 |
| [ranker.py（context ranker）](experiments/versions/v032_context_ranker/ranker.py) | 64-32-1上下文MLP、pairwise/listwise训练和指标 |
| [train.py（context ranker）](experiments/versions/v032_context_ranker/train.py) | 混合深浅/尾部标签的神经排序训练入口 |
| [guide.py（context ranker）](experiments/versions/v032_context_ranker/guide.py) | raw保护的单/双神经候选入围 |
| [audit_p0m.py（context ranker）](experiments/versions/v032_context_ranker/audit_p0m.py) | raw、Actor、线性和神经候选恢复对照 |
| [RESULTS.md（context ranker）](experiments/versions/v032_context_ranker/RESULTS.md) | 尾部覆盖提升、正收益和不稳定回退 |
| [VALIDATION.json（context ranker）](experiments/versions/v032_context_ranker/VALIDATION.json) | 离线指标、P0M、权重指纹和未采用状态 |
| [DESIGN.md（replay Q）](experiments/versions/v033_replay_q/DESIGN.md) | 连续局部搜索轨迹、即时奖励和Bellman训练协议 |
| [features.py（replay Q）](experiments/versions/v033_replay_q/features.py) | current/neighbor/best/progress候选状态特征 |
| [trajectory.py（replay Q）](experiments/versions/v033_replay_q/trajectory.py) | 每步8邻居真实精评和连续状态转移 |
| [collect.py（replay Q）](experiments/versions/v033_replay_q/collect.py) | 训练/验证局部搜索轨迹采集入口 |
| [q_model.py（replay Q）](experiments/versions/v033_replay_q/q_model.py) | 候选Q网络、replay、目标网络和Bellman更新 |
| [train.py（replay Q）](experiments/versions/v033_replay_q/train.py) | 轨迹Q训练和独立验证选择 |
| [search.py（replay Q）](experiments/versions/v033_replay_q/search.py) | raw图Q标注及raw/Q配额控制的图搜索 |
| [audit_p0n.py（replay Q）](experiments/versions/v033_replay_q/audit_p0n.py) | raw、Q最终名额和Q控制图的固定LP审计 |
| [RESULTS.md（replay Q）](experiments/versions/v033_replay_q/RESULTS.md) | 轨迹学习和P0N回退结果 |
| [VALIDATION.json（replay Q）](experiments/versions/v033_replay_q/VALIDATION.json) | 轨迹、Q、P0N、指纹和未采用状态 |
| [DESIGN.md（GroupFlow scale）](experiments/versions/v034_groupflow_scale/DESIGN.md) | 24/48例GroupFlow同起点和等LP对照协议 |
| [audit_p0o.py（GroupFlow scale）](experiments/versions/v034_groupflow_scale/audit_p0o.py) | GroupFlow、固定尺寸、raw拓扑和受限Q比较 |
| [RESULTS.md（GroupFlow scale）](experiments/versions/v034_groupflow_scale/RESULTS.md) | 24例GroupFlow基线复现和9.306%改善 |
| [VALIDATION.json（GroupFlow scale）](experiments/versions/v034_groupflow_scale/VALIDATION.json) | 同集抽样、LP、合法性和聚合结果 |
| [DESIGN.md（random start）](experiments/versions/v035_random_start/DESIGN.md) | 随机合法ECBL游走和24例同题协议 |
| [random_start.py（random start）](experiments/versions/v035_random_start/random_start.py) | 无目标合法拓扑随机游走 |
| [audit_p0p.py（random start）](experiments/versions/v035_random_start/audit_p0p.py) | GroupFlow、参考搜索和16/64步随机起点对照 |
| [RESULTS.md（random start）](experiments/versions/v035_random_start/RESULTS.md) | 随机起点可改善但无法恢复强起点质量 |
| [VALIDATION.json（random start）](experiments/versions/v035_random_start/VALIDATION.json) | 随机定义、24例结果和未采用状态 |
| [DESIGN.md（local walk）](experiments/versions/v036_local_walk/DESIGN.md) | GoodFloorplan类单路径接受/拒绝、Q校准和等预算协议 |
| [walk.py（local walk）](experiments/versions/v036_local_walk/walk.py) | raw、Q阈值与raw安全门三种逐步搜索分支 |
| [audit_p0q.py（local walk）](experiments/versions/v036_local_walk/audit_p0q.py) | 24/48例长游走、等快评分beam和固定28LP审计 |
| [RESULTS.md（local walk）](experiments/versions/v036_local_walk/RESULTS.md) | 长程RL未胜过等预算beam及1024快评分对照 |
| [REFERENCE_NOTES.md（local walk）](experiments/versions/v036_local_walk/REFERENCE_NOTES.md) | GoodFloorplan与Hybrid RL+GA的已实现和未实现部分 |
| [VALIDATION.json（local walk）](experiments/versions/v036_local_walk/VALIDATION.json) | 扩样结果、Q校准、指纹和未采用状态 |
| [DESIGN.md（fast budget）](experiments/versions/v037_fast_budget/DESIGN.md) | Reference-only的256/512/1024快评分等LP预算曲线 |
| [audit_p0r.py（fast budget）](experiments/versions/v037_fast_budget/audit_p0r.py) | 同一初值、proposal、LP种子下的raw beam预算审计 |
| [RESULTS.md（fast budget）](experiments/versions/v037_fast_budget/RESULTS.md) | 1024快评分改善2.899%的分尺寸结果 |
| [VALIDATION.json（fast budget）](experiments/versions/v037_fast_budget/VALIDATION.json) | 24例P0R、无跳过案例、28LP和源指纹 |
| [DESIGN.md（time budget）](experiments/versions/v038_time_budget/DESIGN.md) | 当前公开refiner的10秒时限与512/1024/4096 cap协议 |
| [audit_p0s.py（time budget）](experiments/versions/v038_time_budget/audit_p0s.py) | 实际耗时、fast/LP、停止原因和官方Cost审计 |
| [RESULTS.md（time budget）](experiments/versions/v038_time_budget/RESULTS.md) | 两个种子48例的时间受限结果与不切换决定 |
| [VALIDATION.json（time budget）](experiments/versions/v038_time_budget/VALIDATION.json) | 公开模型指纹、48例聚合和回归结果 |
| [DESIGN.md（relational lookahead）](experiments/versions/v039_relational_lookahead/DESIGN.md) | 全局ECBL动作、关系特征、future-raw/post-sizing Q与raw保底协议 |
| [REFERENCE_NOTES.md（relational lookahead）](experiments/versions/v039_relational_lookahead/REFERENCE_NOTES.md) | 四篇floorplan RL/CBL/GA论文与本版实现的映射和缺口 |
| [operators.py（relational lookahead）](experiments/versions/v039_relational_lookahead/operators.py) | 原ECBL编辑与全局 relocate |
| [environment.py（relational lookahead）](experiments/versions/v039_relational_lookahead/environment.py) | 结构引导global swap/relocate及67维关系动作特征 |
| [features.py（relational lookahead）](experiments/versions/v039_relational_lookahead/features.py) | 菜单raw排名、Actor prior、历史最优和关系动作的Q输入schema |
| [collect.py（relational lookahead）](experiments/versions/v039_relational_lookahead/collect.py) | 候选短程future-raw rollout与MC标签 |
| [collect_actual.py（relational lookahead）](experiments/versions/v039_relational_lookahead/collect_actual.py) | 内部训练状态的真实4-LP post-sizing Q标签 |
| [q_model.py（relational lookahead）](experiments/versions/v039_relational_lookahead/q_model.py) | 3模型ensemble、归一化、pairwise ranking和推理不确定性 |
| [train.py（relational lookahead）](experiments/versions/v039_relational_lookahead/train.py) | future-raw/post-sizing绝对目标及gain-over-raw目标训练入口 |
| [search.py（relational lookahead）](experiments/versions/v039_relational_lookahead/search.py) | Q-controlled图扩展与raw-protected直接对照入口 |
| [portfolio.py（relational lookahead）](experiments/versions/v039_relational_lookahead/portfolio.py) | 原stock raw beam与global/Q探索的候选合并和共享sizing |
| [audit_p0t.py（relational lookahead）](experiments/versions/v039_relational_lookahead/audit_p0t.py) | 三个独立种子的等LP、非等fast-score P0T审计 |
| [RESULTS.md（relational lookahead）](experiments/versions/v039_relational_lookahead/RESULTS.md) | 36例分种子结果、回退和未采用决定 |
| [VALIDATION.json（relational lookahead）](experiments/versions/v039_relational_lookahead/VALIDATION.json) | 129项回归、权重/运行指纹与P0T聚合 |
| [SELECTION.json（relational lookahead）](experiments/versions/v039_relational_lookahead/SELECTION.json) | 公开前冻结的未采用决定与默认入口 |
| [DESIGN.md（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/DESIGN.md) | HyperGCN、seeded ECBL GA、多步PPO和raw保底协议 |
| [REFERENCE_NOTES.md（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/REFERENCE_NOTES.md) | GoodFloorplan、Generalizable CBL和Hybrid RL+GA的映射与缺口 |
| [hypergraph.py（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/hypergraph.py) | block/net/Grouping/MIB超边、节点特征和HyperGCN Actor-Critic |
| [genome.py（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/genome.py) | ECBL结构crossover、global/local mutation和Individual aging |
| [search.py（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/search.py) | beam-seeded GA population与RL archive精修 |
| [train.py（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/train.py) | warmstart与多步clipped PPO训练 |
| [audit_p0u.py（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/audit_p0u.py) | stock/GA/GA+RL的等题内部对照 |
| [RESULTS.md（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/RESULTS.md) | 12例P0U、训练设置与未采用决定 |
| [VALIDATION.json（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/VALIDATION.json) | 132项回归、权重指纹和P0U聚合 |
| [SELECTION.json（hypergraph GA+RL）](experiments/versions/v040_hypergraph_ga_rl/SELECTION.json) | v040未采用决定 |
| [DESIGN.md（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/DESIGN.md) | 完整ECBL record crossover与扩展PPO训练协议 |
| [genome.py（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/genome.py) | block/L/T联合重组、permutation修复与Decoder合法性过滤 |
| [train.py（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/train.py) | 从v040权重出发的12题扩展clipped PPO训练 |
| [audit_p0u.py（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/audit_p0u.py) | semantic GA与父/扩训策略的P0U消融 |
| [RESULTS.md（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/RESULTS.md) | crossover正向结果与扩训未采用决定 |
| [VALIDATION.json（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/VALIDATION.json) | 134项回归、权重与P0U指纹 |
| [SELECTION.json（semantic GA+PPO）](experiments/versions/v041_semantic_ga_ppo/SELECTION.json) | semantic crossover保留、扩训权重不采用 |
| [DESIGN.md（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/DESIGN.md) | GA child上的二元accept/reject和真实sizing终局奖励协议 |
| [policy.py（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/policy.py) | 从v040迁移HyperGCN encoder的accept head与critic |
| [train.py（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/train.py) | GA child采样、4-LP终局奖励和clipped PPO训练 |
| [search.py（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/search.py) | accept/reject精修结果进入GA population |
| [audit_p0u.py（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/audit_p0u.py) | stock/GA/GA+RL的P0V对照 |
| [RESULTS.md（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/RESULTS.md) | 真实终局奖励分布、阈值消融与未采用决定 |
| [VALIDATION.json（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/VALIDATION.json) | 136项回归、权重与P0V指纹 |
| [SELECTION.json（sizing-aware RL）](experiments/versions/v042_sizing_aware_accept_reject/SELECTION.json) | v042未采用决定 |
| [DESIGN.md（action-attention RL）](experiments/versions/v043_action_attention_refinement/DESIGN.md) | 完整 ECBL 布局上的 CBL 状态、全动作 attention 和真实 sizing 奖励协议 |
| [cbl.py（action-attention RL）](experiments/versions/v043_action_attention_refinement/cbl.py) | block 级 CBL 拓扑特征与受影响真/假房间端点特征 |
| [policy.py（action-attention RL）](experiments/versions/v043_action_attention_refinement/policy.py) | HyperGCN + CBL、归一化 query-key actor 和 critic |
| [train.py（action-attention RL）](experiments/versions/v043_action_attention_refinement/train.py) | GA child 菜单采样、listwise warm-start、PPO 和真实 sizing 终止奖励 |
| [search.py（action-attention RL）](experiments/versions/v043_action_attention_refinement/search.py) | improvement-only 全动作精修及 RL child 的 GA/archive 接入 |
| [audit_p0w.py（action-attention RL）](experiments/versions/v043_action_attention_refinement/audit_p0w.py) | stock/GA/GA+RL 与等 raw matched GA 的 P0W 对照 |
| [RESULTS.md（action-attention RL）](experiments/versions/v043_action_attention_refinement/RESULTS.md) | 训练奖励、P0W 消融和未采用依据 |
| [VALIDATION.json（action-attention RL）](experiments/versions/v043_action_attention_refinement/VALIDATION.json) | 回归测试、权重和 P0W 指纹 |
| [SELECTION.json（action-attention RL）](experiments/versions/v043_action_attention_refinement/SELECTION.json) | v043 未采用决定 |
| [DESIGN.md（finalist selector）](experiments/versions/v044_finalist_selector/DESIGN.md) | 真实 sizing 标签、selector 和 raw 安全 finalist 协议 |
| [collect.py（finalist selector）](experiments/versions/v044_finalist_selector/collect.py) | 局部 GA child 菜单的真实4-LP标签采集 |
| [collect_archive.py（finalist selector）](experiments/versions/v044_finalist_selector/collect_archive.py) | 最终 action-RL/GA archive 的真实 sizing 标签采集 |
| [selector.py（finalist selector）](experiments/versions/v044_finalist_selector/selector.py) | 冻结 HyperGCN/CBL backbone 的 sized-quality head |
| [train.py（finalist selector）](experiments/versions/v044_finalist_selector/train.py) | 回归、组内 listwise 和 top-k 诊断训练 |
| [search.py（finalist selector）](experiments/versions/v044_finalist_selector/search.py) | raw 安全槽与 selector finalist hook |
| [audit_p0x.py（finalist selector）](experiments/versions/v044_finalist_selector/audit_p0x.py) | action-only、selector 和 matched GA 的 P0X 对照 |
| [RESULTS.md（finalist selector）](experiments/versions/v044_finalist_selector/RESULTS.md) | 269条标签、selector 排名和 P0X 结果 |
| [VALIDATION.json（finalist selector）](experiments/versions/v044_finalist_selector/VALIDATION.json) | 回归、标签、selector 和 P0X 指纹 |
| [SELECTION.json（finalist selector）](experiments/versions/v044_finalist_selector/SELECTION.json) | v044 未采用决定 |
| [DESIGN.md（diverse archive）](experiments/versions/v045_diverse_archive/DESIGN.md) | 多轨迹 archive 分布、有限 raw 回退与 archive-only 协议 |
| [search.py（diverse archive）](experiments/versions/v045_diverse_archive/search.py) | deterministic + stochastic action-RL archive 轨迹 |
| [audit_p0y.py（diverse archive）](experiments/versions/v045_diverse_archive/audit_p0y.py) | 单路径/多样 archive 与 matched GA 的两种子对照 |
| [RESULTS.md（diverse archive）](experiments/versions/v045_diverse_archive/RESULTS.md) | P0Y 正向但未替换默认入口的结果 |
| [VALIDATION.json（diverse archive）](experiments/versions/v045_diverse_archive/VALIDATION.json) | 回归、预算和 P0Y 指纹 |
| [SELECTION.json（diverse archive）](experiments/versions/v045_diverse_archive/SELECTION.json) | archive-only 推荐、默认入口不变 |
| [DESIGN.md（sizing-probe archive）](experiments/versions/v046_sizing_probe_archive/DESIGN.md) | 搜索内真实 sizing probe、缓存和统一预算协议 |
| [search.py（sizing-probe archive）](experiments/versions/v046_sizing_probe_archive/search.py) | probe accounting、finalist inclusion 和结果复用 |
| [audit_p0z.py（sizing-probe archive）](experiments/versions/v046_sizing_probe_archive/audit_p0z.py) | P0Z probe 与 diverse/GA 对照 |
| [RESULTS.md（sizing-probe archive）](experiments/versions/v046_sizing_probe_archive/RESULTS.md) | probe未获得质量收益的原因与边界 |
| [VALIDATION.json（sizing-probe archive）](experiments/versions/v046_sizing_probe_archive/VALIDATION.json) | 回归、预算和P0Z结果 |
| [SELECTION.json（sizing-probe archive）](experiments/versions/v046_sizing_probe_archive/SELECTION.json) | probe未采用决定 |
| [DESIGN.md（RL proposal GA）](experiments/versions/v047_rl_proposal_ga/DESIGN.md) | action policy作为GA offspring proposal generator的协议 |
| [search.py（RL proposal GA）](experiments/versions/v047_rl_proposal_ga/search.py) | proposal菜单缓存、raw安全门和GA offspring接入 |
| [audit_p0aa.py（RL proposal GA）](experiments/versions/v047_rl_proposal_ga/audit_p0aa.py) | proposal GA、GA raw和matched GA的P0AA对照 |
| [RESULTS.md（RL proposal GA）](experiments/versions/v047_rl_proposal_ga/RESULTS.md) | proposal接入成功但聚合未超过GA的结果 |
| [VALIDATION.json（RL proposal GA）](experiments/versions/v047_rl_proposal_ga/VALIDATION.json) | 回归、预算和P0AA结果 |
| [SELECTION.json（RL proposal GA）](experiments/versions/v047_rl_proposal_ga/SELECTION.json) | v047未采用决定 |
| [DESIGN.md（算子 Q）](experiments/versions/v048_operator_q/DESIGN.md) | 原架构瓶颈、论文映射及六种邻域 |
| [moves.py（算子 Q）](experiments/versions/v048_operator_q/moves.py) | 扫描线落位、交换及实际矩形评分 |
| [search.py（算子 Q）](experiments/versions/v048_operator_q/search.py) | 初始 LP、动作掩码、邻域预算与调度控制 |
| [policy.py（算子 Q）](experiments/versions/v048_operator_q/policy.py) | 六动作价值网络及冻结权重 |
| [cases.py（算子 Q）](experiments/versions/v048_operator_q/cases.py) | 内部原始分片采样与 GroupFlow 初值 |
| [rewards.py（算子 Q）](experiments/versions/v048_operator_q/rewards.py) | 用训练参考尺度重标回放奖励 |
| [train.py（算子 Q）](experiments/versions/v048_operator_q/train.py) | 多分支转移采集与拟合 Q |
| [audit.py（算子 Q）](experiments/versions/v048_operator_q/audit.py) | 同起点、固定预算的控制消融及旧搜索对照 |
| [RESULTS.md（算子 Q）](experiments/versions/v048_operator_q/RESULTS.md)、[SELECTION.json（算子 Q）](experiments/versions/v048_operator_q/SELECTION.json) | 72 题证据、复现命令、预算及源码和权重指纹 |
| [lp.py（v049）](experiments/versions/v049_axis_slack_q/lp.py)、[search.py（v049）](experiments/versions/v049_axis_slack_q/search.py) | 单轴联合尺寸和坐标、真实几何验收与预算 |
| [cases.py（v049）](experiments/versions/v049_axis_slack_q/cases.py)、[policy.py（v049）](experiments/versions/v049_axis_slack_q/policy.py)、[train.py（v049）](experiments/versions/v049_axis_slack_q/train.py) | 审计分片、v020 起点、轴对称动作价值与反事实训练 |
| [audit.py（v049）](experiments/versions/v049_axis_slack_q/audit.py)、[RESULTS.md（v049）](experiments/versions/v049_axis_slack_q/RESULTS.md) | 36 题同初值、固定和学习调度的消融及复现命令 |
| [search.py（v050）](experiments/versions/v050_residual_contacts/search.py)、[DESIGN.md（v050）](experiments/versions/v050_residual_contacts/DESIGN.md) | 接触面空闲区间、单块重插入和双块联合重放 |
| [audit.py（v050）](experiments/versions/v050_residual_contacts/audit.py)、[RESULTS.md（v050）](experiments/versions/v050_residual_contacts/RESULTS.md) | 60 题同初值、仅接触修复和 v039 后续修复的对照与复现 |
| [train.py（v051）](experiments/versions/v051_v020_operator_q_finetune/train.py)、[DESIGN.md（v051）](experiments/versions/v051_v020_operator_q_finetune/DESIGN.md) | 从 v048 已选 Q 继承权重，在 v020 训练初值上继续拟合六邻域价值 |
| [audit.py（v051）](experiments/versions/v051_v020_operator_q_finetune/audit.py)、[RESULTS.md（v051）](experiments/versions/v051_v020_operator_q_finetune/RESULTS.md) | v020、父 Q 与微调 Q 的同初值配对，48 题证据及采用状态 |
| [CHECKPOINTS.json（v051）](experiments/versions/v051_v020_operator_q_finetune/CHECKPOINTS.json)、[SELECTION.json（v051）](experiments/versions/v051_v020_operator_q_finetune/SELECTION.json) | 父权重、参考尺度与微调权重的角色和指纹，以及不替换默认入口的记录 |
| [pipeline.py（v052）](experiments/versions/v052_legalize_topology_geometry_ab/pipeline.py)、[DESIGN.md（v052）](experiments/versions/v052_legalize_topology_geometry_ab/DESIGN.md) | Transformer 仅合法化、ECBL 快速拓扑筛选及两套最终几何 A/B |
| [audit.py（v052）](experiments/versions/v052_legalize_topology_geometry_ab/audit.py)、[RESULTS.md（v052）](experiments/versions/v052_legalize_topology_geometry_ab/RESULTS.md) | 同输入 A/B、拓扑后 A/B、近等时预算与采用边界 |
| [CHECKPOINTS.json（v052）](experiments/versions/v052_legalize_topology_geometry_ab/CHECKPOINTS.json)、[SELECTION.json（v052）](experiments/versions/v052_legalize_topology_geometry_ab/SELECTION.json) | 三模型角色指纹及“最终几何选 A、拓扑集成暂缓”的决定 |
| [collection.py（v053）](experiments/versions/v053_topology_a_ranker/collection.py)、[ranker.py（v053）](experiments/versions/v053_topology_a_ranker/ranker.py)、[train.py（v053）](experiments/versions/v053_topology_a_ranker/train.py) | 自建拓扑特征、A-Cost 标签和残差排序器失败基线 |
| [RESULTS.md（v053）](experiments/versions/v053_topology_a_ranker/RESULTS.md)、[SELECTION.json（v053）](experiments/versions/v053_topology_a_ranker/SELECTION.json) | 自建 MLP 的 top-1 回退、oracle 空间和“不复用导致失败”的记录 |
| [collection.py（v054）](experiments/versions/v054_context_a_ranker/collection.py)、[train.py（v054）](experiments/versions/v054_context_a_ranker/train.py) | CrossMenuEnvironment、45维 Actor 上下文、A 标签采集及原 ContextRanker 训练 |
| [evaluate.py（v054）](experiments/versions/v054_context_a_ranker/evaluate.py)、[RESULTS.md（v054）](experiments/versions/v054_context_a_ranker/RESULTS.md) | 复用 ContextRanker 的开发验证与冻结 holdout 端到端结果 |
| [CHECKPOINTS.json（v054）](experiments/versions/v054_context_a_ranker/CHECKPOINTS.json)、[SELECTION.json（v054）](experiments/versions/v054_context_a_ranker/SELECTION.json) | 原 v032 ranker 格式、A-Cost 权重指纹及 context1 集成决定 |
| [cases.py（v055）](experiments/versions/v055_topology_a_q/cases.py)、[search.py（v055）](experiments/versions/v055_topology_a_q/search.py) | 冻结 Transformer 合法化起点、前沿扩展与 A 后布局验收 |
| [policy.py（v055）](experiments/versions/v055_topology_a_q/policy.py)、[train.py（v055）](experiments/versions/v055_topology_a_q/train.py) | 已覆盖动作掩码、反事实 A 奖励与拟合多步 Q |
| [audit.py（v055）](experiments/versions/v055_topology_a_q/audit.py)、[RESULTS.md（v055）](experiments/versions/v055_topology_a_q/RESULTS.md) | 同合法化初值及同预算的 raw、自适应、一步和多步调度对照 |
| [policy.py（v056）](experiments/versions/v056_topology_rollout_q/policy.py)、[train.py（v056）](experiments/versions/v056_topology_rollout_q/train.py) | 配对父节点特征、终局 Cost 回传及内部整题门槛校准 |
| [audit.py（v056）](experiments/versions/v056_topology_rollout_q/audit.py)、[DESIGN.md（v056）](experiments/versions/v056_topology_rollout_q/DESIGN.md)、[RESULTS.md（v056）](experiments/versions/v056_topology_rollout_q/RESULTS.md) | 同预算对照、保留与解除门槛的效果 |
| [profile.py（v057）](experiments/versions/v057_shared_geometry_budget/profile.py)、[audit.py（v057）](experiments/versions/v057_shared_geometry_budget/audit.py)、[search.py（v057）](experiments/versions/v057_shared_geometry_budget/search.py) | 内部完整 A 墙钟采样、共同上限首测与限时 raw 筛选 |
| [DESIGN.md（v057）](experiments/versions/v057_shared_geometry_budget/DESIGN.md)、[RESULTS.md（v057）](experiments/versions/v057_shared_geometry_budget/RESULTS.md) | 首次预算对照与阶段截止失真分析 |
| [search.py（v058）](experiments/versions/v058_measured_geometry_budget/search.py)、[audit.py（v058）](experiments/versions/v058_measured_geometry_budget/audit.py) | 完整 A、单候选和三候选的共同实耗记账及逐题配对 |
| [DESIGN.md（v058）](experiments/versions/v058_measured_geometry_budget/DESIGN.md)、[RESULTS.md（v058）](experiments/versions/v058_measured_geometry_budget/RESULTS.md) | 实测预算规则、回退、置信区间与复现入口 |
| [search.py（v059）](experiments/versions/v059_contact_a_oracle/search.py)、[collect.py（v059）](experiments/versions/v059_contact_a_oracle/collect.py)、[analyze.py（v059）](experiments/versions/v059_contact_a_oracle/analyze.py) | 两类接触动作和限时 A、可续跑的配对采集、首轮与两轮收益拆解 |
| [DESIGN.md（v059）](experiments/versions/v059_contact_a_oracle/DESIGN.md)、[RESULTS.md（v059）](experiments/versions/v059_contact_a_oracle/RESULTS.md) | 384 题内部样本、实际候选与事后最优 |
| [policy.py（v060）](experiments/versions/v060_contact_a_ranker/policy.py)、[train.py（v060）](experiments/versions/v060_contact_a_ranker/train.py)、[evaluate.py（v060）](experiments/versions/v060_contact_a_ranker/evaluate.py) | 两种模型容量、分层训练和门槛校准、留出曲线 |
| [DESIGN.md（v060）](experiments/versions/v060_contact_a_ranker/DESIGN.md)、[RESULTS.md（v060）](experiments/versions/v060_contact_a_ranker/RESULTS.md)、[SELECTION.json（v060）](experiments/versions/v060_contact_a_ranker/SELECTION.json) | 冻结检查点、容量对照、门槛消融与采用决定 |
| [search.py（v061）](experiments/versions/v061_uncapped_topology/search.py)、[audit.py（v061）](experiments/versions/v061_uncapped_topology/audit.py) | 两档确定性 raw 展开及共享完整 A 的内部分尺寸对照 |
| [DESIGN.md（v061）](experiments/versions/v061_uncapped_topology/DESIGN.md)、[RESULTS.md（v061）](experiments/versions/v061_uncapped_topology/RESULTS.md) | 去时间限额的候选规则、解码控制和真实增量 |
| [audit.py（v062）](experiments/versions/v062_wide_uncapped_topology/audit.py)、[DESIGN.md（v062）](experiments/versions/v062_wide_uncapped_topology/DESIGN.md)、[RESULTS.md（v062）](experiments/versions/v062_wide_uncapped_topology/RESULTS.md) | 大规模原题的原起点复核、按软约束补候选及十六入围评测 |
| [search.py（v063）](experiments/versions/v063_public_uncapped_topology/search.py)、[DESIGN.md（v063）](experiments/versions/v063_public_uncapped_topology/DESIGN.md) | 复用 v061、v062 与两版 Q 的同起点候选生成、几何缓存及阶段计时 |
| [search.py（v064）](experiments/versions/v064_four_step_shortlist/search.py)、[audit.py（v064）](experiments/versions/v064_four_step_shortlist/audit.py) | 原四步 raw 缓存、同算量软约束入围和全缓存真实终局诊断 |
| [DESIGN.md（v064）](experiments/versions/v064_four_step_shortlist/DESIGN.md)、[RESULTS.md（v064）](experiments/versions/v064_four_step_shortlist/RESULTS.md) | 入围与终局选择损失、候选结果和复现实验 |
| [train.py（v065）](experiments/versions/v065_four_step_a_ranker/train.py)、[DESIGN.md（v065）](experiments/versions/v065_four_step_a_ranker/DESIGN.md) | 完整 A 候选标签、线性收益回归和独立验证配对 |
| [RESULTS.md（v065）](experiments/versions/v065_four_step_a_ranker/RESULTS.md) | 相同 A 调用数下的排序器与启发式对照 |
| [curve.py（v066）](experiments/versions/v066_ranker_scale/curve.py)、[DESIGN.md（v066）](experiments/versions/v066_ranker_scale/DESIGN.md)、[RESULTS.md（v066）](experiments/versions/v066_ranker_scale/RESULTS.md) | 嵌套训练集、两档容量、固定第三席和独立验证 |
| [DESIGN.md（v019）](experiments/versions/v019_graph_advantage/DESIGN.md)、[train.py（v019）](experiments/versions/v019_graph_advantage/train.py) | 原拓扑 Actor 的第二轮训练，仅以同策略 greedy 结果中心化训练回报 |
| [本轮重训报告](../../docs/GRAPH_PPO_RETRAIN_20261124.md)、[MODEL.json（v018）](experiments/versions/v018_graph_ppo/MODEL.json)、[EVALUATION.json（v018）](experiments/versions/v018_graph_ppo/EVALUATION.json)、[RESULTS.md（v018）](experiments/versions/v018_graph_ppo/RESULTS.md) | 范围纠正、实际训练量、等工作量与限时对照，及尚未确认的收益 |
| [summarize_graph_retraining.py](../../scripts/summarize_graph_retraining.py) | 校验最终训练、实际物理工作量和源指纹，生成无原始坐标的模型/验证摘要及公开前冻结决定 |
| [MODEL.json（v019）](experiments/versions/v019_graph_advantage/MODEL.json)、[EVALUATION.json（v019）](experiments/versions/v019_graph_advantage/EVALUATION.json)、[RESULTS.md（v019）](experiments/versions/v019_graph_advantage/RESULTS.md) | 基线重训的实际工作量、回退结果及重复题审计 |
| [SELECTION.json（v018）](experiments/versions/v018_graph_ppo/SELECTION.json)、[SELECTION.json（v019）](experiments/versions/v019_graph_advantage/SELECTION.json) | 公开前冻结，不替换默认 v032 的决定 |
| [VALIDATION.json（v018）](experiments/versions/v018_graph_ppo/VALIDATION.json)、[VALIDATION.json（v019）](experiments/versions/v019_graph_advantage/VALIDATION.json) | 121 项相关检查、公开基本验收、单独初始化计时及源/权重指纹 |
| [test_graph_advantage.py](../../tests/test_graph_advantage.py)、[benchmark_graph_advantage.py](../../scripts/benchmark_graph_advantage.py) | 控制变量的精确期望梯度检查，以及原/关闭/v018/v019 四者新题等工作量对照 |
| `experiments/versions/v019_graph_advantage/checkpoints/retrain_20261124/`、`benchmarks/graph_advantage_fixed_20261124/` | 本地权重、逐图物理评价与训练日志，以及新题实际布局对照 |
| [DESIGN.md（v018）](experiments/versions/v018_graph_ppo/DESIGN.md)、[rollout.py（v018）](experiments/versions/v018_graph_ppo/rollout.py) | 保持原拓扑职责，按完整菜单排名训练孩子保留、前沿与父节点搜索 |
| [train.py（v018）](experiments/versions/v018_graph_ppo/train.py)、[inference.py（v018）](experiments/versions/v018_graph_ppo/inference.py) | 六规模图搜索重训、实际尺寸终局奖励，以及直接加载进原 v032 推理类 |
| [RL_GRAPH_TRAINING_V1.md](../../docs/RL_GRAPH_TRAINING_V1.md)、[test_graph_ppo.py](../../tests/test_graph_ppo.py) | 保持角色的协议、掩码概率、图一致性、Actor 确实改变拓扑搜索的检查 |
| [compare_selection_previous.py](../../scripts/compare_selection_previous.py)、[benchmark_graph_ppo.py](../../scripts/benchmark_graph_ppo.py) | 补齐 v017-v032 整版本对照，并独立比较旧 Actor、关闭 Actor 和新拓扑 Actor |
| `experiments/versions/v018_graph_ppo/checkpoints/retrain_20261124/` | 本地 `initial.npz`、逐八更新检查点、`final.npz`、`training.jsonl`、`geometry.jsonl`、`report.json` |
| `benchmarks/selection_v017_vs_v032_20261124/`、`graph_ppo_fixed_20261124/`、`graph_ppo_timed_20261124/` | 本地原策略直接对照、保持职责的等工作量/限时测试及完整坐标 |
| [STATUS.md（v017）](experiments/versions/v017_selection_ppo/STATUS.md) | 用户纠正的职责迁移问题；v017 仅保留归档，未替换原拓扑搜索 |
| [DESIGN.md（v017）](experiments/versions/v017_selection_ppo/DESIGN.md)、[search.py（v017）](experiments/versions/v017_selection_ppo/search.py) | 已停止的精评调度实验，改变了 PPO 职责，不作为原拓扑 PPO 改进 |
| [features.py（v017）](experiments/versions/v017_selection_ppo/features.py)、[policy.py（v017）](experiments/versions/v017_selection_ppo/policy.py) | 84 维静态关系观测、94/178 维 Actor/Critic、训练归一化和新权重格式 |
| [simulator.py（v017）](experiments/versions/v017_selection_ppo/simulator.py)、[train.py（v017）](experiments/versions/v017_selection_ppo/train.py) | 仅揭示所选结果的缓存环境、最优分奖励、纯 PPO 和监督热启动对照训练 |
| [PPO_RETRAIN_20261124.md](../../docs/PPO_RETRAIN_20261124.md)、[RL_SELECTION_PPO_V1.md](../../docs/RL_SELECTION_PPO_V1.md) | 当前 Actor 失效的已知原因、新任务、输入隔离和训练/部署契约 |
| [collect_selection_ppo.py](../../scripts/collect_selection_ppo.py)、[evaluate_selection_ppo.py](../../scripts/evaluate_selection_ppo.py)、[benchmark_selection_ppo.py](../../scripts/benchmark_selection_ppo.py) | 全候选物理评估、独立反事实对照及真实等工作量/限时布局复核 |
| [summarize_selection_ppo.py](../../scripts/summarize_selection_ppo.py) | 汇总独立 LP 监督、实际 PPO 交互、参数变化和真实工作量配对统计 |
| [test_selection_ppo.py](../../tests/test_selection_ppo.py) | 无未来结果泄漏、回报一致性、结构距离、图可重复与实际 PPO 参数更新 |
| `benchmarks/selection_ppo_training_20261124/`、`selection_ppo_validation_20261124/` | 本地 `config.json`、`tables.jsonl`、`candidates.jsonl`、`summary.json`；真实 LP 记录、拓扑和坐标，不提交 Git |
| `benchmarks/selection_ppo_live_fixed_20261124/`、`selection_ppo_live_timed_20261124/` | 本地逐例配置、布局及实际搜索/LP 工作量，区分完整等工作量与限时结果 |
| `experiments/versions/v017_selection_ppo/checkpoints/retrain_20261124/` | 本地监督、纯 PPO、热启动 PPO 的独立检查点、`selected.npz`、`training.jsonl` 和完整 `report.json` |
| [DESIGN.md（v016）](experiments/versions/v016_work_control/DESIGN.md)、[engine.py](experiments/versions/v016_work_control/engine.py) | 固定 LP 工作量的三方法对照，以及初值限额和逐候选计划 LP 调度 |
| [greedy.py（v016）](experiments/versions/v016_work_control/greedy.py)、[sizing.py（v016）](experiments/versions/v016_work_control/sizing.py) | 显式 observer 记录实际完成的 LP 前缀，不修改历史尺寸算法 |
| [model.py（v016）](experiments/versions/v016_work_control/model.py)、[RL_QUALITY_BUDGET_V2.md](../../docs/RL_QUALITY_BUDGET_V2.md) | 62 维预算条件模型加载校验、监督及计数协议 |
| [RESULTS.md（v016）](experiments/versions/v016_work_control/RESULTS.md)、[FIXED_WORK.json](experiments/versions/v016_work_control/FIXED_WORK.json)、[MODEL.json（v016）](experiments/versions/v016_work_control/MODEL.json) | 等 LP 对照、整题聚类统计、预算前缀模型的训练与独立误差 |
| [TIMED_WORK.json](experiments/versions/v016_work_control/TIMED_WORK.json)、[SELECTION.json（v016）](experiments/versions/v016_work_control/SELECTION.json)、[VALIDATION.json（v016）](experiments/versions/v016_work_control/VALIDATION.json) | 限时对照、公开前冻结的实验状态、单元回归与验收指纹 |
| [my_optimizer.py（v033）](../initial_placement/experiments/versions/v033_budgeted_quality/my_optimizer.py) | 新控制器和预算条件模型的官方实验入口 |
| [benchmark_work_control.py](../../scripts/benchmark_work_control.py)、[analyze_work_control.py](../../scripts/analyze_work_control.py) | 固定拓扑、无 Actor/有 Actor 搜索的相同 LP 数对照和整题聚类统计 |
| [collect_budgeted_quality.py](../../scripts/collect_budgeted_quality.py)、[fit_budgeted_quality.py](../../scripts/fit_budgeted_quality.py) | 采集 1/2/4/8/16 LP 前缀，训练组内选择预算模型并独立验证 |
| [benchmark_budgeted_quality.py](../../scripts/benchmark_budgeted_quality.py)、[test_work_control.py](../../tests/test_work_control.py) | 旧版/预算调度/预算预测限时比较及前缀、格式、超时合同检查 |
| `benchmarks/work_control_fixed_20261123/`、`budget_quality_training_20261123/`、`budget_quality_validation_20261123/`、`budget_quality_timed_20261123/` | 本地配置、完整逐题记录、原始几何、拓扑编码、LP 前缀和摘要；原始结果不提交 Git |
| `experiments/versions/v016_work_control/checkpoints/budgeted_quality_20261123.npz` | 本地预算条件树模型，Actor 权重仍沿用 v010 |
| [run_ppo.py](../../scripts/run_ppo.py) | 一条命令运行本机演示或 FloorSet-Lite 两阶段训练，输出终端结果表 |
| [audit_ppo.py](../../scripts/audit_ppo.py) | 冻结策略的训练记录、全参数梯度、动作分布与等几何预算随机对照；完整输出保存在本地 `experiments/benchmarks/ppo-audit-*/` |
| [benchmark_soft_observation.py](../../scripts/benchmark_soft_observation.py) | 复用内部初值、配置和种子比较旧/新 PPO 与固定拓扑，输出本地逐例指标和坐标 |
| [plot_soft_observation.py](../../scripts/plot_soft_observation.py) | 从本地配对结果导出最大改善、最大回退和大规模布局图 |
| [SOFT_OBSERVATION_EVALUATION_20261123.md](../../docs/SOFT_OBSERVATION_EVALUATION_20261123.md) | 24 题双种子实测、软约束差异、计时边界与图片复现 |
| [RL_SEARCH_V4.md](../../docs/RL_SEARCH_V4.md) | 拓扑图快筛、规范解码、独立预算和延迟精评协议 |
| [RL_QUALITY_TARGET_V1.md](../../docs/RL_QUALITY_TARGET_V1.md) | 官方 gap 形式、固定预测参考、优化后监督和训练/验证边界 |
| [features.py（v013）](experiments/versions/v013_calibrated_quality/features.py) | 允许输入的参考特征与精评前候选观测；不接收候选优化结果 |
| [models.py（v013）](experiments/versions/v013_calibrated_quality/models.py) | CPU 岭回归/随机特征模型、严格权重模式与分组训练 |
| [objective.py（v013）](experiments/versions/v013_calibrated_quality/objective.py) | 单题固定参考的官方 gap、软违反惩罚与合法成本封顶 |
| [environment.py（v013）](experiments/versions/v013_calibrated_quality/environment.py) | 保留 Actor 原观测，单独计算校准及优化后预测排序分 |
| [geometry.py（v013）](experiments/versions/v013_calibrated_quality/geometry.py) | 固定 room LP 传入统一目标，比较实际 warm/LP 布局 |
| [greedy.py（v013）](experiments/versions/v013_calibrated_quality/greedy.py)、[sizing.py（v013）](experiments/versions/v013_calibrated_quality/sizing.py) | 保留尺寸生成机制，统一贪心/退火/LP 评价目标 |
| [search.py（v013）](experiments/versions/v013_calibrated_quality/search.py) | 预测引导拓扑搜索，最终重新评价实际硬合法布局 |
| [DESIGN.md（v013）](experiments/versions/v013_calibrated_quality/DESIGN.md) | 两类偏差、来源、数据选择与预测局限 |
| [MODEL.json（v013）](experiments/versions/v013_calibrated_quality/MODEL.json) | 两个模型的训练、选择、误差和源码/权重指纹；完整记录留在本地 |
| [RESULTS.md（v013）](experiments/versions/v013_calibrated_quality/RESULTS.md)、[VALIDATION.json（v013）](experiments/versions/v013_calibrated_quality/VALIDATION.json) | 统一目标改善、原回归器闭环回退、73 项检查及 v030 验收 |
| [models.py（v014）](experiments/versions/v014_bounded_quality/models.py) | bootstrap 随机阈值树，预测组件变化不超出训练目标范围 |
| [environment.py（v014）](experiments/versions/v014_bounded_quality/environment.py) | 逐树潜在质量均值、树间分歧与实际评分分离 |
| [search.py（v014）](experiments/versions/v014_bounded_quality/search.py) | 有界质量前沿，保持 v013 的实际尺寸/几何目标 |
| [DESIGN.md（v014）](experiments/versions/v014_bounded_quality/DESIGN.md)、[MODEL.json（v014）](experiments/versions/v014_bounded_quality/MODEL.json) | 回归器外推问题、树模型选择、来源与局限 |
| [RESULTS.md（v014）](experiments/versions/v014_bounded_quality/RESULTS.md)、[VALIDATION.json（v014）](experiments/versions/v014_bounded_quality/VALIDATION.json) | 组件误差与闭环质量分离、77 项检查、保留失败原型 |
| [search.py（v015）](experiments/versions/v015_deferred_quality/search.py)、[DESIGN.md（v015）](experiments/versions/v015_deferred_quality/DESIGN.md) | 原始前沿搜索、有限窗口预测入围与原始最好候选保护 |
| [RESULTS.md（v015）](experiments/versions/v015_deferred_quality/RESULTS.md)、[VALIDATION.json（v015）](experiments/versions/v015_deferred_quality/VALIDATION.json)、[SELECTION.json](experiments/versions/v015_deferred_quality/SELECTION.json) | 81 项检查、固定算量复核、来源指纹及公开前采用决定 |
| [QUALITY_TARGET_ALIGNMENT_20261123.md](../../docs/QUALITY_TARGET_ALIGNMENT_20261123.md) | 评分链修正、独立候选排序、历史选择复核和完整布局效果 |
| [fit_layout_quality_references.py](../../scripts/fit_layout_quality_references.py) | 4000 内部训练输入拟合参考尺度，384 内部验证例只计算误差 |
| [collect_post_sizing_quality.py](../../scripts/collect_post_sizing_quality.py) | 采集不同拓扑的原始观测与真实完整尺寸评价结果 |
| [fit_post_sizing_quality.py](../../scripts/fit_post_sizing_quality.py) | 按完整训练题分组，以加权入围遗憾选择优化后模型 |
| [fit_bounded_post_quality.py](../../scripts/fit_bounded_post_quality.py) | 复用原监督，按训练整题留出选择树深、叶子、混合与分歧惩罚 |
| [audit_calibrated_selection.py](../../scripts/audit_calibrated_selection.py) | 在历史冻结布局上隔离检验最终选择错序，不重跑搜索 |
| [benchmark_calibrated_quality.py](../../scripts/benchmark_calibrated_quality.py) | 对照原 8 候选、v012、统一目标与优化后预测的完整内部求解 |
| [benchmark_bounded_quality.py](../../scripts/benchmark_bounded_quality.py) | 相同初值与默认预算下比较校准原始快分与有界优化后预测 |
| [benchmark_deferred_quality.py](../../scripts/benchmark_deferred_quality.py) | 相同原始前沿、默认预算下检验搜索后质量排序 |
| [ablate_deferred_quality.py](../../scripts/ablate_deferred_quality.py) | 逐题验证拓扑缓存相同，固定七次精评/112 LP 排除算量差异 |
| [test_calibrated_quality.py](../../tests/test_calibrated_quality.py) | 官方公式一致性、错序回归、标签隔离、模型及搜索合同 |
| [test_bounded_quality.py](../../tests/test_bounded_quality.py) | 极端外推保持训练目标范围、格式隔离与实际最终评分 |
| [test_deferred_quality.py](../../tests/test_deferred_quality.py) | 原始缓存分不变、仅一次后置预测、原始最好候选及零预算 |
| [my_optimizer.py（v030）](../initial_placement/experiments/versions/v030_calibrated_quality/my_optimizer.py) | GroupFlow 与统一校准目标的官方入口；默认关闭效果较差的回归预测 |
| [my_optimizer.py（v031）](../initial_placement/experiments/versions/v031_bounded_quality/my_optimizer.py) | GroupFlow、统一校准目标与有界树质量先验的官方入口 |
| [my_optimizer.py（v032）](../initial_placement/experiments/versions/v032_deferred_quality/my_optimizer.py) | GroupFlow 与搜索后预测入围的官方入口 |
| `experiments/versions/v013_calibrated_quality/checkpoints/references_20261123.npz`、`post_sizing_20261123.npz` | 本地参考尺度与优化后组件模型，不提交 Git |
| `experiments/benchmarks/calibrated-quality-references-20261123/report.json` | 本地完整训练选择、分组超参数与参考误差报告 |
| `experiments/versions/v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz` | 本地冻结树集成权重，仅来自原 288 个训练候选 |
| `experiments/benchmarks/bounded-quality-fit-20261123/report.json`、`bounded-quality-validation-20261123/summary.json` | 本地树模型选择、独立候选误差与完整布局对照 |
| `experiments/benchmarks/deferred-quality-validation-20261123/summary.json`、`deferred-quality-fixed-work-20261123/summary.json` | 本地限时对照与完全相同拓扑缓存/精评量的隔离复核；各目录记录坐标和逐例诊断 |
| `experiments/benchmarks/post-sizing-quality-training-r2-20261123/`、`post-sizing-quality-validation-20261123/` | 本地 `config.json`、`records.jsonl`、`layouts.jsonl` 和 `summary.json`，保留候选及真实优化结果 |
| [screening.py（v011）](experiments/versions/v011_guided_topology/screening.py) | 与 InputObjective 一致的向量化快分与 13 维特征 |
| [environment.py（v011）](experiments/versions/v011_guided_topology/environment.py) | 动作分层、定向非相邻交换、缓存与 36 维候选 |
| [search.py（v011）](experiments/versions/v011_guided_topology/search.py) | 策略/质量双通道搜索前沿和完整精评时间预留原型 |
| [search.py（v012）](experiments/versions/v012_budgeted_guided/search.py) | 延迟精评循环，允许实际余时内的入围候选尝试 |
| [DESIGN.md（v011）](experiments/versions/v011_guided_topology/DESIGN.md)、[DESIGN.md（v012）](experiments/versions/v012_budgeted_guided/DESIGN.md) | 建议判断、版本来源、默认配置及局限 |
| [RESULTS.md（v011）](experiments/versions/v011_guided_topology/RESULTS.md)、[VALIDATION.json（v011）](experiments/versions/v011_guided_topology/VALIDATION.json) | 训练划分开发结果、精评预留问题及冻结原型指纹 |
| [RESULTS.md（v012）](experiments/versions/v012_budgeted_guided/RESULTS.md)、[VALIDATION.json（v012）](experiments/versions/v012_budgeted_guided/VALIDATION.json) | 内部质量回退、61 项检查、来源指纹与官方基本验收 |
| [GUIDED_TOPOLOGY_EVALUATION_20261123.md](../../docs/GUIDED_TOPOLOGY_EVALUATION_20261123.md) | 建议判断、完整消融、逐规模质量、真实搜索量及代理错序诊断 |
| [benchmark_guided_topology.py](../../scripts/benchmark_guided_topology.py) | 同预算比较原 8/64 候选和新级联搜索，原始指标/坐标留在本地 benchmarks/ |
| [test_guided_topology.py](../../tests/test_guided_topology.py)、[test_budgeted_guided.py](../../tests/test_budgeted_guided.py) | 快分口径、候选覆盖、缓存、预算、推迟 LP 和限时精评检查 |
| [my_optimizer.py（v029）](../initial_placement/experiments/versions/v029_guided_topology/my_optimizer.py) | GroupFlow 与 v012 的官方七参数入口 |
| `experiments/benchmarks/guided-topology-validation-20261123/config.json`、`records.jsonl`、`layouts.jsonl`、`summary.json` | 本机三组对照配置、逐运行搜索与评分诊断、坐标和汇总，不提交 Git |
| `experiments/benchmarks/guided-topology-development-20261123/benchmark_source.py` | 本机保留 v011 开发时的基准脚本，与开发汇总内指纹一致 |
| `experiments/benchmarks/soft-observation-effect-20261123/summary.json`、`records.jsonl`、`layouts.jsonl` | 本机完整配对汇总、逐运行指标和原始布局，不提交 Git |
| `experiments/benchmarks/soft-observation-effect-20261123/layout_comparison.png`、`plot_selection.json` | 本机图片及按规则选择的对照样例 |
| [PPO_DIAGNOSIS_20261123.md](../../docs/PPO_DIAGNOSIS_20261123.md) | 现有 PPO 的实测限制、原因证据与改进实验顺序 |
| [RL_OBSERVATION_V2.md](../../docs/RL_OBSERVATION_V2.md) | 三类软违反的共同分母、13/36 维字段及 v2 检查点语义 |
| [DESIGN.md（v010）](experiments/versions/v010_soft_observation/DESIGN.md) | 统计观测补齐的范围、来源和训练/推理边界 |
| [environment.py（v010）](experiments/versions/v010_soft_observation/environment.py) | 保留原候选采样，追加当前软违反统计及候选变化 |
| [policy.py（v010）](experiments/versions/v010_soft_observation/policy.py) | v2 权重读写、按特征名迁移及原 PPOTrainer |
| [search.py（v010）](experiments/versions/v010_soft_observation/search.py) | 使用新观测的逐步奖励训练 |
| [inference.py（v010）](experiments/versions/v010_soft_observation/inference.py) | 使用新观测的初始尺寸优先推理 |
| [train.py（v010）](experiments/versions/v010_soft_observation/train.py) | 内部训练、观测范围、候选变化及新增权重更新日志 |
| [VALIDATION.json（v010）](experiments/versions/v010_soft_observation/VALIDATION.json) | 42 项测试、32 步短训练、公开基本合法性与源码/权重指纹 |
| [RESULTS.md（v010）](experiments/versions/v010_soft_observation/RESULTS.md) | 新输入学习证据、集成验证和仍缺失的结构观测 |
| [test_soft_observation.py](../../tests/test_soft_observation.py) | 统计语义、迁移兼容性、梯度及训练推理一致性 |
| [my_optimizer.py（v028）](../initial_placement/experiments/versions/v028_soft_observation_ppo/my_optimizer.py) | GroupFlow 与新观测 PPO 的官方入口 |
| `experiments/versions/v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz` | 本机短训练 v2 权重，仅验证集成，不代表质量改进 |
| `experiments/versions/v010_soft_observation/runs/integration_20261123/train.log` | 本机内部训练来源、观测范围和新增参数更新记录 |
| [DESIGN.md（v004）](experiments/versions/v004_floorset_training/DESIGN.md) | 官方训练分片、参考扰动、PPO 权重继承和验证范围 |
| [cases.py（v004）](experiments/versions/v004_floorset_training/cases.py) | 读取训练分片参考矩形、掩码已知输入、生成合法 ECBL 扰动初值 |
| [train.py（v004）](experiments/versions/v004_floorset_training/train.py) | 预训练、微调、重抽及权重来源记录 |
| [cases.py（v005）](experiments/versions/v005_groupflow_training/cases.py) | 从审计分片提取输入并生成 GroupFlow 初值 |
| [train.py（v005）](experiments/versions/v005_groupflow_training/train.py) | GroupFlow 初值微调、逐次更新日志和阶段权重 |
| [validate.py（v005）](experiments/versions/v005_groupflow_training/validate.py) | 在内部验证集成对比较多份 PPO 权重的官方公式成本 |
| [RESULTS.md（v005）](experiments/versions/v005_groupflow_training/RESULTS.md) | 本轮交互步、检查点和内部验证集成本 |
| [sizing.py（v006）](experiments/versions/v006_annealed_sizing/sizing.py) | 全单元提案、快速解码评分、退火接受和位置 LP |
| [search.py（v006）](experiments/versions/v006_annealed_sizing/search.py) | 初始拓扑、逐步训练及轮末推理的尺寸评价和预算 |
| [validate.py（v006）](experiments/versions/v006_annealed_sizing/validate.py) | 同一初值下比较固定拓扑搜索和完整推理 |
| [RESULTS.md（v006）](experiments/versions/v006_annealed_sizing/RESULTS.md) | 尺寸试探、温度对照、位置 LP 基线与公开基本验收 |
| [cases.py（v007）](experiments/versions/v007_annealed_reward_ppo/cases.py) | 按需读取受审计的分片并生成 GroupFlow 初值 |
| [train.py（v007）](experiments/versions/v007_annealed_reward_ppo/train.py) | 采集新版逐步奖励、更新 PPO 并保存阶段权重 |
| [checkpoint.py（v007）](experiments/versions/v007_annealed_reward_ppo/checkpoint.py) | 加载策略及其训练所用的尺寸配置 |
| [validate.py（v007）](experiments/versions/v007_annealed_reward_ppo/validate.py) | 同初值、同尺寸评价及同限时的旧新策略对照 |
| [RESULTS.md（v007）](experiments/versions/v007_annealed_reward_ppo/RESULTS.md) | 新奖励训练规模、权重和配对评测结果 |
| [my_optimizer.py（v026）](../initial_placement/experiments/versions/v026_groupflow_adapted_ppo/my_optimizer.py) | 接上新奖励训练的 PPO 权重 |
| [search.py（v008）](experiments/versions/v008_sizing_first/search.py) | 初始尺寸优先、短轮和逐次评价计时 |
| [validate.py（v008）](experiments/versions/v008_sizing_first/validate.py) | 固定拓扑及原、新预算的等限时对照 |
| [topology_ablation.py（v008）](experiments/versions/v008_sizing_first/topology_ablation.py) | 不限时比较 PPO 搜拓扑与等次数的固定拓扑尺寸搜索 |
| [RESULTS.md（v008）](experiments/versions/v008_sizing_first/RESULTS.md) | 尺寸试探深度、限时复核和不限时拓扑对照 |
| [test_sizing_first.py](../../tests/test_sizing_first.py) | 尺寸评价预留、短轮和保底布局的检查 |
| [my_optimizer.py（v027）](../initial_placement/experiments/versions/v027_groupflow_sizing_first/my_optimizer.py) | 优先尺寸评价的官方求解入口 |
| [validate.py（v009）](experiments/versions/v009_pretrained_direct/validate.py) | 用本题输入分排构造 ECBL 起点，比较预训练 PPO 和固定拓扑尺寸搜索 |
| [DESIGN.md（v009）](experiments/versions/v009_pretrained_direct/DESIGN.md) | 无 GroupFlow 初值、检查点和不限时对照的复现命令 |
| [RESULTS.md（v009）](experiments/versions/v009_pretrained_direct/RESULTS.md) | 分排起点下的拓扑收益和官方 Cost 封顶诊断 |
| [test_annealed_sizing.py](../../tests/test_annealed_sizing.py) | 尺寸覆盖、预算、回退及训练推理状态隔离 |
| [my_optimizer.py（v025）](../initial_placement/experiments/versions/v025_groupflow_annealed/my_optimizer.py) | GroupFlow 与尺寸退火版 PPO 的官方入口 |
| [test_floorset_ppo_training.py](../../tests/test_floorset_ppo_training.py) | 扰动合法性、重抽边界与权重继承验证 |
| [benchmark_holdout.py](../../scripts/benchmark_holdout.py) | 在去重后的内部验证集上比较 v020 与 v023，记录双检查点指纹 |
| [search.py](search.py) | 公共接口，加载策略、接收第一阶段合法初值和执行推理 |
| [DESIGN.md（v003）](experiments/versions/v003_topology_ppo/DESIGN.md) | ECBLλ、逐步奖励、轮末评价及适用范围 |
| [ecbl.py](experiments/versions/v003_topology_ppo/ecbl.py) | S/L/T 编解码、FB 动作、墙约束图与确定性锚点处理 |
| [environment.py](experiments/versions/v003_topology_ppo/environment.py) | 未优化状态、合法动作表和策略观测 |
| [sizing.py](experiments/versions/v003_topology_ppo/sizing.py) | 固定拓扑下枚举尺寸候选，每个候选重新解码并求位置 LP |
| [search.py（v003）](experiments/versions/v003_topology_ppo/search.py) | 共用一步转移、两种评分频率、预算和最佳输出 |
| [ppo.py](experiments/versions/v003_topology_ppo/ppo.py) | 随候选集变化的分类策略、价值网络、GAE、clipped PPO 和权重读写 |
| [cases.py](experiments/versions/v003_topology_ppo/cases.py) | 合成初值和经过审计的内部训练分片与 v020 初值接口 |
| [train.py（v003）](experiments/versions/v003_topology_ppo/train.py) | 采集在线奖励并训练 PPO，写入新的本地 .npz 权重 |
| [infer.py](experiments/versions/v003_topology_ppo/infer.py) | 从交接 JSON 或指定的合成样例执行轮末评价搜索 |
| [validate.py（v003）](experiments/versions/v003_topology_ppo/validate.py) | 三种规模的相同策略轨迹对照、自动检查和源码指纹 |
| [VALIDATION.json（v003）](experiments/versions/v003_topology_ppo/VALIDATION.json) | 合成 PPO 训练和端点布局对照的实测摘要 |
| [test_ecbl_ppo.py](../../tests/test_ecbl_ppo.py) | 论文图例、跨轮状态、实际评分频率、PPO 梯度和两阶段接线测试 |
| [my_optimizer.py（v023）](../initial_placement/experiments/versions/v023_topology_ppo/my_optimizer.py) | 对接 v020 及独立 PPO 检查点的官方七参数入口 |
| [RESULTS.md（v024）](../initial_placement/experiments/versions/v024_groupflow_ppo/RESULTS.md) | v004_reference 在官方公开验证集上的 GroupFlow 成对成本与用时 |
| [RL_HANDOFF_V2.md](../../docs/RL_HANDOFF_V2.md) | 当前固定 room 接口、原始输入及预算/回退约定 |
| [RL_HANDOFF.md](../../docs/RL_HANDOFF.md) | 保留 v1 的分离 DAG 历史方案 |
| [geometry.py](geometry.py) | 当前 v002 公共入口，导出 FixedRooms 和固定 room 位置 LP |
| [requirements-geometry.txt](requirements-geometry.txt) | 独立几何后端和合成检查的固定依赖，不包含 PyTorch |
| [DESIGN.md（v002）](experiments/versions/v002_fixed_rooms/DESIGN.md) | 固定 room 内的偏移 LP、硬检查和实际评价 |
| [rooms.py](experiments/versions/v002_fixed_rooms/rooms.py) | 只读 room 分区、block→room 映射、给定尺寸和指纹 |
| [checks.py（v002）](experiments/versions/v002_fixed_rooms/checks.py) | 原硬约束、给定尺寸和 room 内包含关系复核 |
| [geometry.py（v002）](experiments/versions/v002_fixed_rooms/geometry.py) | 一次限时位置 LP，不改变 room 或尺寸 |
| [validate.py（v002）](experiments/versions/v002_fixed_rooms/validate.py) | 新模型及历史回归检查、固定 room 合成运行和指纹 |
| [VALIDATION.json（v002）](experiments/versions/v002_fixed_rooms/VALIDATION.json) | 53 项检查和三个合成规模的实测摘要 |
| [test_fixed_rooms.py](../../tests/test_fixed_rooms.py) | 固定 room/尺寸、空 room、越界、软计数和 LP 目标回归 |
| [DESIGN.md（v001）](experiments/versions/v001_lp_geometry/DESIGN.md) | 历史可变外框与 z 搜索模型，已由 v002 替代 |
| [contracts.py](experiments/versions/v001_lp_geometry/contracts.py) | 官方输入适配、掩码、配置及结果类型 |
| [topology.py](experiments/versions/v001_lp_geometry/topology.py) | 分离 DAG 的提取、传递约简及非重叠覆盖验证 |
| [checks.py](experiments/versions/v001_lp_geometry/checks.py) | 实际矩形硬检查与 Boundary/Grouping/MIB 统计 |
| [objective.py](experiments/versions/v001_lp_geometry/objective.py) | 固定的输入可得代理目标，供几何与 RL 共用 |
| [geometry.py（v001）](experiments/versions/v001_lp_geometry/geometry.py) | 历史几何算法；v002 仅复用其通用稀疏 LP 求解包装 |
| [validate.py](experiments/versions/v001_lp_geometry/validate.py) | 运行合成测试及 21/70/120 模块合成检查，记录环境和源码指纹 |
| [VALIDATION.json](experiments/versions/v001_lp_geometry/VALIDATION.json) | 30 项合成测试及三个合成规模的实测摘要，不是官方分数 |
| [test_rl_geometry.py](../../tests/test_rl_geometry.py) | 显式导入 v001 的历史 30 项回归，测试逻辑不变 |
| [model.py](model.py) | 固定特征顺序，逐候选输出一个预期收益 |
| [train.py](train.py) | 验证候选数据，用 Smooth L1 拟合收益，保存独立权重 |
| `data/train_candidates.pt` | 候选生成器的预定输出，包含特征和离线收益标签 |
| `checkpoints/model.pt` | 训练生成的本地权重，附带特征顺序和数据指纹 |
| `checkpoints/v003_ecbl_synthetic.npz` | 以下合成训练命令生成的功能验证权重 |
| `experiments/benchmarks/ppo-*/summary.md` | 一键入口生成的结果表，同目录存放检查点、逐例数据和运行日志 |
| `checkpoints/v004_reference.npz`、`checkpoints/v004_v020.npz` | 手动分阶段命令的本地预训练和微调输出 |

## FloorSet-Lite 预训练与微调

<details>
<summary>手动分阶段运行和公开验收</summary>

从本机仓库根目录运行。两个阶段都使用 `project/ml/initial_placement/data/transformer` 中已审计的 FloorSet-Lite **训练分片**。目录包含 manifest.json、split_audit.json 和原始分片。预训练需要 PyTorch 来读取数据，以及 requirements-geometry.txt 的几何依赖。[数据协议](../../docs/DATA_PROTOCOL.md)

```powershell
$rlPython = '.\project\.venv\Scripts\python.exe'
$rlPackage = 'project.ml.layout_refinement.experiments.versions.v004_floorset_training'
$rlData = 'project/ml/initial_placement/data/transformer'
$rlWeights = Join-Path (Get-Location).Path 'project/ml/layout_refinement/checkpoints'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
```

生成预训练权重时执行以下命令。

```powershell
& $rlPython -B -X utf8 -m "$rlPackage.train" --internal-data $rlData --initial-source reference --perturb-steps 4 --seed 173 --output "$rlWeights/v004_reference.npz"
```

已有 `v004_reference.npz` 时可直接进入微调。微调需要 `project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt`，以及本机项目环境中的 Numba 和 Clarabel。Windows Python 3.10 项目环境的补充依赖如下。

```powershell
& $rlPython -m pip install "numba==0.57.1" "llvmlite==0.40.1" "clarabel==0.9.0"
```

权重和依赖齐备后，用已有预训练权重继续训练。

```powershell
& $rlPython -B -X utf8 -m "$rlPackage.train" --internal-data $rlData --initial-source v020 --init-checkpoint "$rlWeights/v004_reference.npz" --learning-rate 0.001 --seed 174 --output "$rlWeights/v004_v020.npz"
```

上例每阶段使用默认的 4 次 PPO 更新，每次采 2 条轨迹。用 `--updates`、`--cases-per-update` 调整训练量。每次更新至多抽取目标轨迹数乘以 `--attempts-per-case` 个实例，默认倍率为 4。日志和检查点记录实际轨迹数、拒绝理由和几何调用。加载父检查点后，轮长、候选数和尺寸试探等默认继承，优化器和轨迹从本次训练重新建立。重复训练使用新的输出路径。

比较检查点时固定内部验证集，把 `FLOORSET_RL_CHECKPOINT` 指向对应权重，每个检查点写一个新结果。v023 对每个验证样例先用 v020 生成布局，再做 PPO 轮末评价。

```powershell
$env:FLOORSET_RL_CHECKPOINT = "$rlWeights/v004_v020.npz"
& $rlPython -B -X utf8 project/scripts/benchmark_holdout.py --versions v020_refined_reference v023_topology_ppo --output project/.tmp-v004-v020-holdout.json
```

冻结所选权重后，用统一脚本运行公开验收。

```powershell
$env:FLOORSET_RL_CHECKPOINT = "$rlWeights/v004_v020.npz"
& $rlPython -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v023_topology_ppo/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

</details>

## ECBL 搜索与训练

从仓库根目录使用安装了 requirements-geometry.txt 的 Python。独立 PPO 在 CPU 上运行。下例用 8 模块合成样例训练，保存 3 次 PPO 更新后的权重，然后在新的 21 模块布局上搜索 3 轮，每轮 4 步。训练命令只写新文件，重复训练时选择新的输出路径。

```powershell
$python = '.\project\.venv\Scripts\python.exe'
$package = 'project.ml.layout_refinement.experiments.versions.v003_topology_ppo'
$weights = 'project/ml/layout_refinement/checkpoints/v003_ecbl_synthetic.npz'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
& $python -B -m "$package.train" --synthetic --blocks 8 --updates 3 --cases-per-update 2 --steps-per-episode 4 --episodes 3 --size-trials 3 --seed 173 --output $weights
& $python -B -m "$package.infer" --checkpoint $weights --synthetic-blocks 21 --max-steps 12 --max-episodes 3 --seed 19021
```

使用真实初值时向 infer 传入 `--input handoff.json`，其中 `problem` 是按名称给出的七个 solve 输入，`initial` 包含 `schema_version=1`、原编号的 `layout` 和 `producer`。默认从布局提取 ECBL。也可显式提供 `initial.topology`，填写 `encoding="ecbl/v1"`、S 列表（FB 用字符串 `"FB"`）及 L、T 二进制字符串。指定 `--output` 可保存合法坐标。集成到已有 Python 求解器时使用以下调用。

```python
from project.ml.layout_refinement.search import InitialPlacement, SearchBudget, TopologyRefiner

refiner = TopologyRefiner.from_checkpoint(checkpoint_path)
result = refiner.refine(problem, InitialPlacement(stage_one_layout), SearchBudget(max_steps=48))
positions = result.layout
```

v003 的 `--internal-data project/ml/initial_placement/data/transformer` 可从 v020 初值直接训练。预训练后微调使用上面的 v004 入口。v023 默认从自己版本目录的 `checkpoints/policy.npz` 加载第二阶段权重，也可通过 `FLOORSET_RL_CHECKPOINT` 指定。第一阶段从 v020 自己的检查点初始化。

几何调用数指逐尺寸的 LP 接口调用。一次拓扑评价可以调用多次。起点评价只在训练时发生一次。尺寸搜索保持参考尺寸、已知固定块及锚点独立，几何失败仍继续当前拓扑。默认每轮 8 步、最多 5 种尺寸，连续 4 个轮末未刷新最佳代价时停止；从检查点加载会恢复训练时的搜索配置。训练每步的奖励只用于更新 PPO。与轮末相关的停止判断只读取轮末评分。

合成验证通过 80 项测试。同一份策略权重在 21、70、120 模块上各走 3 轮、每轮 4 步。逐步评分每例执行 13 次尺寸搜索、39 次 LP，轮末评分每例执行 3 次尺寸搜索、9 次 LP。两种模式逐例返回相同的合法最佳布局。120 模块例的第二阶段用时分别为 0.845 秒和 0.318 秒。训练脚本用独立的 8 模块随机样例做了 72 步交互，这组观测用于验证流程。内部训练与官方成绩需使用 v020 权重和对应数据另行验证。[验证记录](experiments/versions/v003_topology_ppo/VALIDATION.json)

复现该对照可使用 `python -B -m project.ml.layout_refinement.experiments.versions.v003_topology_ppo.validate --checkpoint <上述权重路径> --output <新的验证摘要路径>`。

## 几何优化调用

从仓库根目录使用独立 Python 3.10 环境；当前课程第一阶段清单中的 SciPy 1.8 不支持透传线程限制，本组件单独固定 NumPy 1.23.5 与 SciPy 1.11.4。不会修改第一阶段依赖清单。

```powershell
python -m venv project/.venv
& .\project\.venv\Scripts\python.exe -m pip install -r project/ml/layout_refinement/requirements-geometry.txt
& .\project\.venv\Scripts\python.exe -B -X utf8 -m unittest project.tests.test_fixed_rooms project.tests.test_rl_geometry -v
```

下面是可直接执行的最小示例。实际集成时，将第一阶段输出作为 `initial`，将官方 `solve` 的七个参数交给 `ProblemInput.from_solve`；再传入上游解码的 rooms、映射和本次给定尺寸。

```python
import numpy as np
from project.ml.layout_refinement.geometry import (
    FixedRooms, ProblemInput, optimize_geometry,
)

initial = np.array([[0., 0., 1., 1.], [5., 1., 1., 1.]])
problem = ProblemInput.from_solve(
    2, [1., 1.], [[0, 1, 1.]], [], [], np.zeros((2, 5)), None,
)
rooms = FixedRooms(
    rooms=[[0., 0., 3., 2.], [3., 0., 3., 2.]],
    block_to_room=[0, 1],
    block_sizes=[[1., 1.], [1., 1.]],
)
result = optimize_geometry(problem, rooms, initial, max_seconds=1.0, seed=0)
# 失败时保留外层当前状态；不能把新 room 之外的旧布局当作执行成功。
layout = result.layout if result.status == "ok" else initial.copy()
print(result.status, result.cost, layout.tolist())
```

`rooms` 接受 `FixedRooms` 或协议中的 `fixed_rooms/v1` 字典；明确拒绝纯分离 DAG 和 `None`。Rooms 必须组成不重叠的矩形分区，空房间显式保留且不进入实际 block 输出，一个 room 最多分配一个 block。给定尺寸放不下或预放置在所属 room 外时返回不可行，不修改 room 或尺寸。

每次调用最多求解一个 LP，变量只有实际 block 的横纵偏移和线长/软间隙辅助量；没有外框、尺寸变量或面积系数。`GeometryConfig` 只配置间隙、位移和接触余量；原 `max_shape_trials` 不再适用。尺寸 z 搜索移到上游，改变尺寸后须重新解码全部 rooms。

结果 `schema_version=2`，成功时包含 `cost`、`objective_id` 和 `soft_violations`；超时、不可行和错误返回 `layout=None`。`diagnostics` 记录固定 room 指纹、固定外框、调用数和实际指标。若旧布局满足新 rooms 及尺寸，保留它作为最佳缓存候选；否则不能用它冒充本次成功结果。

软约束仍通过 `evaluate_soft_constraints(problem, layout)` 针对实际 block 统计，不读取标签。LP 的 Boundary 距离参考固定 room 外框，仅作候选引导；最终 Boundary 与面积按实际 block 外接框评价，不能用 room 外框替代。外层奖励仍用同一个 `InputObjective(problem)` 比较实际布局。

本次 v002 的 23 项新检查及 v001 的 30 项回归全部通过；21/70/120 模块固定 room 合成检查均硬合法、room/尺寸不变且代理成本不增加，函数耗时约 0.006/0.015/0.024 秒。记录见 v002 的 `VALIDATION.json`。复现使用 `python -B -m project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.validate --output project/ml/layout_refinement/experiments/versions/v002_fixed_rooms/runs/<新运行>/validation.json`，已有记录不覆盖。

v003 的合成记录单独归档，v001 与 v002 各自保留当时的验证记录。

## 数据接口

后续的数据生成器从第一阶段输出的合法布局出发，生成并离线评估单块平移、连通分量整体平移和同组贴边动作。第一轮可以只收集前两类。按原始布局划分数据，同一题的动作与多轮状态使用同一数据划分。每个训练文件为一个 PyTorch 字典，约定如下。

| 字段 | 内容 |
|---|---|
| `feature_names` | 字符串列表，顺序与 `model.FEATURE_NAMES` 一致 |
| `features` | 浮点张量 `[候选数, 9]`，每行对应一个动作 |
| `gains` | 浮点张量 `[候选数]`，当前布局成本减去候选布局成本。数值越大，改进越大 |

特征包含三类动作的独热标记、横纵位移除以总目标面积的平方根、移动模块数占比、移动面积占比、受影响连线权重占比，以及移动模块是否接触当前外接框。第一版收集合法候选，包括收益为负或为零的动作。硬约束检查与布局落位由候选生成和执行层负责。

## 独立训练

生成训练数据后，从仓库根目录运行。输出默认保存为本目录的 `checkpoints/model.pt`。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = 'project/ml/layout_refinement/data/train_candidates.pt'
& $python -B -X utf8 project/ml/layout_refinement/train.py --data $data --check-data
& $python -B -X utf8 project/ml/layout_refinement/train.py --data $data
```

`--check-data` 只验证文件结构并执行前向计算。权重记录特征顺序、训练数据指纹与每轮损失。
