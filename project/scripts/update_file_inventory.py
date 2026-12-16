"""Update the project README file inventory from tracked and nonignored files."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT/'project'

DESCRIPTIONS = {
    'driver.py': '原L-BFGS-B内核的低开销反向通信驱动',
    'cache.py': '第一阶段原生几何核的持久编译缓存',
    'job.py': '单GPU后台任务、资源日志与明确退出状态',
    'check_driver.py': '有界二次函数上的优化器ABI逐位对照',
    'cache_audit.py': '首次缓存创建与后续新进程初始化审计',
    'METHOD.md': '完整输入输出、算法实现与验收口径',
    'DRIVER_PARITY.json': '优化器驱动的数值与迭代一致性记录',
    'CACHE_AUDIT.json': '首次编译及后续缓存命中、构造耗时',
    'INTERNAL_SELECTION_PLAN.json': '新内部样本排除清单与事前选型规则',
    'SCIPY_LICENSE.txt': 'L-BFGS-B派生驱动保留的SciPy许可证',
    'README.md': '目录入口、文件级介绍与修改位置',
    'AGENTS.md': '版本保护、数据隔离和单GPU工作约定',
    '.gitignore': '数据、权重和完整输出的忽略规则',
    '.gitattributes': '归档源、证据、校准和时间表的字节保护',
    'GUIDE.md': '官方接口、环境和统一验收命令',
    'input.py': '模块、引脚、约束组token及关系编码',
    'model.py': '神经网络架构和预测头',
    'output.py': '面积/共享形状解码和固定几何恢复',
    'loss.py': '原训练监督、几何和位移目标',
    'my_optimizer.py': '本版本官方MyOptimizer接口入口',
    'continuous.py': '中心/共享形状的连续候选优化',
    'geometry.py': '几何优化、输出与实际硬约束检查',
    'conic.py': '位置/形状联合面积锥合法化',
    'projection.py': '可分线长二次模型、共享形状面积界与稀疏锥投影',
    'topology.py': '分离DAG的提取、验证或传递边约简',
    'contracts.py': '阶段输入适配、掩码、配置和结果类型',
    'rooms.py': '固定room分区、给定尺寸和block映射校验',
    'ecbl.py': 'ECBL三序列、空房间和墙约束图解码',
    'environment.py': '原始布局上的合法拓扑动作和策略观测',
    'sizing.py': '固定拓扑的尺寸搜索和逐候选位置LP',
    'topology_ablation.py': '不限时比较拓扑搜索与等次数尺寸重启',
    'ppo.py': '分类策略、价值估计、GAE与PPO更新',
    'search.py': '拓扑搜索入口、跨轮状态和评分调度',
    'cases.py': '合成输入和内部训练初值适配',
    'infer.py': '从初值或合成输入执行轮末评价推理',
    'CHECKPOINTS.json': '多阶段模型的权重位置与角色',
    'checks.py': '实际矩形硬检查和三类软约束违反统计',
    'objective.py': '固定输入尺度的搜索代理目标',
    'requirements-geometry.txt': '独立几何后端和合成检查的固定依赖',
    'validate.py': '合成验证、运行指标和源码指纹记录',
    'VALIDATION.json': '组件验证结果、环境和源码指纹',
    'kernels.py': '缓存质量统计、关系选择与几何内核',
    'scanline.py': '逐位等价的Numba扫描线候选',
    'legalize.py': '候选生成、搜索调度及硬合法检查',
    'contact_repair.py': '保持硬几何的短程分组接触修复',
    'polish.py': '固定尺寸QP、原始指标与质量保护',
    'neighborhood.py': '共享形状、可移动外框与线长支撑平面搜索',
    'discrete.py': '未采用的固定尺寸MILP软约束修复',
    'neural_conic.py': '方向预测引导的面积锥投影研究',
    'neural_candidates.py': '神经原始预测候选及独立保护接收',
    'proxy.py': '输入/原神经输出特征和训练参考成本代理',
    'portfolio.py': '残余软约束候选组合的内部研究',
    'alternate.py': '另一参考目标的限时候选生成研究',
    'alternate_conic.py': '限时面积锥投影研究',
    'fit_quality_proxies.py': '3000训练例双代理拟合、1024内部例只验证',
    'multistart.py': '额外起点、接触精修及保护筛选',
    'DESIGN.md': '本版本算法、约束、来源和局限',
    'RESULTS.md': '实验结果、选择依据及公开验收状态',
    'MODEL.json': '源码/校准/权重指纹及冻结状态',
    'PROXY_CALIBRATION.json': '仅训练数据拟合的输入代理校准',
    'INTERNAL_EVIDENCE.json': '内部比较、样本与源码指纹',
    'QUALITY_AUDIT.json': '逐例质量比较及保护条件审计',
    'config.json': '原始命令、数据/源码/权重及环境指纹',
    'summary.json': '逐例本地成本、solve时间与验收状态',
    'diagnostics.json': '官方逐例线长、面积和硬软违反',
    'score_breakdown.json': '官方公式各项、计时、来源与贡献',
    'per_case.csv': '逐例绝对指标、参考值、时间与权重',
    'INDEX.md': '全部正式运行及结果索引',
    'benchmark_postprocess.py': '固定内部布局成对精修；计时不冒充完整solve',
    'benchmark_holdout.py': '干净内部原始任务与显式变体的完整求解比较',
    'update_file_inventory.py': '根据Git维护README的每文件目录树',
    'test_optimizer.py': '统一官方输入、完整solve计时和坐标重评分',
    'run_ppo.py': '一键运行PPO演示或两阶段训练并生成结果摘要',
    'experiment_store.py': '归档指纹、不可变版本和结果索引',
    'score_report.py': '按固定官方Alpha历史时间表重算各指标',
    'profile_optimizer.py': '同步阶段与初始化计时审计',
    'fit_reference_proxy.py': '固定Transformer及训练数据的岭回归代理研究',
    'select_checkpoint.py': '干净内部验证集上的检查点复核',
    'audit_data_split.py': '原始样本级重复/共享几何及公开重合审计',
    'audit_ppo.py': '冻结策略、梯度、动作分布与等预算随机对照的内部审计',
    'audit_p0.py': '无GroupFlow参考初值的候选oracle、动作收益和多搜索种子P0审计',
    'audit_p0c.py': '固定LP比较stock/coverage raw与普通/强化Actor的P0C审计',
    'audit_p0d.py': '固定LP比较raw、旧Actor和结构观测新Actor的P0D审计',
    'audit_p0e.py': '固定LP比较raw、旧Actor、排序监督Actor和监督后PPO的P0E审计',
    'audit_p0f.py': '固定LP比较raw、局部Actor、跨菜单1/2名额和混合入围的P0F审计',
    'audit_entropy.py': '不同PPO熵系数的排序、策略熵和固定LP最终布局审计',
    'audit_p0g.py': '同一局部Actor的1/2/3个最终入围名额固定LP审计',
    'coverage.py': '多样几何入围窗口和可配置强Actor图搜索控制',
    'deep_labels.py': '多父节点深度监督、来源覆盖和真实post-sizing候选标签',
    'collect_deep.py': '跨深度父菜单的深层排序标签采集入口',
    'train_deep.py': '浅层与深层标签合并的跨菜单质量排序训练',
    'audit_p0h.py': 'raw、局部、浅层和深层跨菜单入围固定LP审计',
    'basket.py': 'raw/Actor/动作来源/深度/分位确定性候选入篮',
    'audit_p0i.py': '固定搜索图的32候选sampled oracle覆盖审计',
    'tail_data.py': '完整raw缓存分位候选及真实post-sizing标签',
    'collect_tail.py': '训练与验证尾部候选标签采集入口',
    'tail_ranking.py': '保留全缓存raw排名的硬负样本pairwise训练',
    'train_tail.py': '尾部硬负样本Actor训练和验证选择',
    'tail_value.py': '显式全缓存raw排名恢复评分与校准分类器',
    'train_tail_value.py': '尾部恢复评分拟合和独立验证',
    'train_tail_classifier.py': '尾部恢复概率训练与阈值校准',
    'audit_p0j.py': 'raw、直接Actor及尾部恢复模型的固定LP审计',
    'audit_p0k.py': '等实际LP的raw优先、随机拓扑与纯尺寸控制审计',
    'audit_p0l.py': '等28LP的多父节点扩展与粗筛精评对照',
    'audit_p0m.py': 'raw、Actor、线性和上下文神经候选恢复对照',
    'ranker.py': '候选上下文神经MLP、排序训练和验证指标',
    'trajectory.py': '连续局部搜索邻居精评、即时奖励和状态转移',
    'q_model.py': '候选Q网络、replay、目标网络和Bellman训练',
    'audit_p0n.py': 'raw、Q最终名额与Q控制图搜索固定LP审计',
    'audit_p0o.py': 'GroupFlow初值、固定尺寸及拓扑/Q搜索的等LP放大对照',
    'random_start.py': '无目标硬合法ECBL随机游走起点生成',
    'audit_p0p.py': 'GroupFlow、参考搜索和16/64步随机起点等LP对照',
    'observation.py': 'v3菜单结构Actor观测、v2迁移和raw边际奖励',
    'labels.py': '参考扰动菜单的候选分层选择和真实post-sizing标签',
    'ranking.py': 'pairwise/listwise Actor梯度、更新和排序验证指标',
    'train_ranker.py': '按内部验证菜单选择post-sizing排序监督检查点',
    'finetune_ppo.py': '从排序监督Actor继续raw边际PPO微调',
    'cross_ranking.py': '同题跨菜单候选标签、训练和排序验证指标',
    'train_cross.py': '跨菜单pairwise/listwise Actor训练和检查点选择',
    'benchmark_soft_observation.py': '旧新PPO同初值、预算和种子的内部布局效果对照',
    'plot_soft_observation.py': '配对布局的最大改善、最大回退与大规模图示',
    'SOFT_OBSERVATION_EVALUATION_20261123.md': '新版PPO双种子质量、软约束、时间与布局对照结果',
    'benchmark_guided_topology.py': '原8/64候选与拓扑快筛的同预算内部对照',
    'RL_SEARCH_V4.md': '拓扑候选图、规范解码、快筛预算与延迟尺寸精评协议',
    'GUIDED_TOPOLOGY_EVALUATION_20261123.md': '大候选池与延迟精评的消融、真实搜索量和质量回退诊断',
    'RL_QUALITY_TARGET_V1.md': '统一官方gap形式、固定预测参考与优化后质量监督协议',
    'QUALITY_TARGET_ALIGNMENT_20261123.md': '参考校准、优化后预测、选择错序和完整布局质量的分层验证',
    'fit_layout_quality_references.py': '允许输入的参考尺度拟合与干净内部验证误差',
    'collect_post_sizing_quality.py': '精评前观测与真实拓扑尺寸优化结果采集',
    'fit_post_sizing_quality.py': '完整训练题分组的优化后预测和入围遗憾选择',
    'audit_calibrated_selection.py': '历史冻结布局的最终选择错序复核',
    'benchmark_calibrated_quality.py': '目标校准与优化后预测的四组同预算内部对照',
    'fit_bounded_post_quality.py': '训练整题留出选择有界树预测及分歧惩罚',
    'benchmark_bounded_quality.py': '校准原始评分与有界质量预测的配对内部对照',
    'benchmark_deferred_quality.py': '原始前沿搜索后预测入围的配对内部对照',
    'engine.py': '固定工作量搜索、LP前缀及限时预算调度',
    'benchmark_work_control.py': '固定拓扑、无Actor和Actor搜索的等实际LP多题对照',
    'collect_budgeted_quality.py': '完整拓扑、原始几何及1/2/4/8/16次LP前缀采集',
    'fit_budgeted_quality.py': '按完整训练题选择预算条件树模型并独立验证',
    'benchmark_budgeted_quality.py': '旧入口、预算调度及预算预测的重复限时比较',
    'analyze_work_control.py': '多种子配对成本与按原始题聚类的bootstrap统计',
    'RL_QUALITY_BUDGET_V2.md': '计划LP数条件输入、前缀目标和实际工作量计数协议',
    'FIXED_WORK.json': '三方法等实际LP量对照、聚类区间和完整性审计',
    'TIMED_WORK.json': '独立限时对照、实际LP量及配对聚类统计',
    'collect_selection_ppo.py': '全候选真实LP结果和无未来标签输入的选择PPO训练表',
    'evaluate_selection_ppo.py': '训练内选权重后独立对照原始、随机、监督与PPO选择',
    'benchmark_selection_ppo.py': '新PPO、监督热启动及原始排序的实际等LP布局对照',
    'summarize_selection_ppo.py': '真实几何监督、PPO交互及成对布局的完整性汇总',
    'compare_selection_previous.py': '补齐v017与原v032的同初值同实际工作量直接对照',
    'benchmark_graph_ppo.py': '原推理实现内比较旧Actor、关闭Actor及重训拓扑Actor',
    'benchmark_graph_advantage.py': '新题比较原Actor、关闭Actor及两轮同职责重训权重',
    'summarize_graph_retraining.py': '核验物理工作量及源指纹，汇总模型与公开前冻结决定',
    'GRAPH_PPO_RETRAIN_20261124.md': '纠正PPO职责迁移，汇总原拓扑Actor重训、对照及局限',
    'test_graph_advantage.py': '训练控制变量不改变期望策略梯度的精确枚举检查',
    'rollout.py': '按原分支图规则采样排名并以真实最终布局奖励训练',
    'RL_GRAPH_TRAINING_V1.md': '保持13/36输入和拓扑搜索职责的图排名PPO训练协议',
    'simulator.py': '仅在动作执行后揭示结果的反事实选择环境',
    'RL_SELECTION_PPO_V1.md': '精评选择Actor/Critic、历史最优奖励及缓存交互计数协议',
    'PPO_RETRAIN_20261124.md': '现有PPO失效原因、新任务对齐及独立重训方案',
    'ablate_deferred_quality.py': '相同拓扑缓存与固定LP/尺寸次数的质量预测隔离复核',
    'features.py': '允许输入与精评前原始拓扑的显式质量特征',
    'models.py': '质量回归/树集成模型及严格权重模式',
    'greedy.py': '统一目标下的初始尺寸与局部贪心评价',
    'screening.py': '输入代理快评分与向量化软约束统计',
    'PPO_DIAGNOSIS_20261123.md': '现有PPO瓶颈、配对诊断与下一轮消融计划',
    'RL_OBSERVATION_V2.md': '完整软约束统计、13/36维输入和v2策略权重协议',
    'environment.py': '拓扑候选、原始布局与策略观测提取',
    'policy.py': 'CPU策略、观测版本与旧权重迁移',
    'inference.py': '尺寸优先推理和新版策略观测',
    'train_transformer.py': '单GPU训练、内部验证和恢复',
    'transformer_dataset.py': '原始分片、审计绑定、允许几何和干净划分',
    'fetch_transformer_data.py': '固定原始分片下载和SHA校验',
}


def describe(path):
    if 'v067_ecbl_room_q' in path.parts:
        roles = {
            'larger12.npz': 'v160 使用的冻结 ECBL 策略权重，最多尝试 12 次',
            'collect.py': '在审计后的内部数据上采集 v159 合法初值和求解耗时',
            'data.py': '复核分片和样例身份，生成仅用于训练的布局扰动',
            'rooms.py': '从 ECBL 墙图生成局部动作，求解房间内偏移',
            'search.py': '逐次选择未尝试动作，复核合法性和质量界',
            'policy.py': '有限步数拟合 Q、动作掩码和权重读写',
            'train.py': '在内部训练初值上执行候选动作并拟合各步价值',
            'evaluate.py': '固定 v159 初值，对照等预算规则和学习策略',
            'TRAINING.json': '训练和开发配置、冻结权重指纹、去重内部验证结果',
        }
        if path.name in roles:
            return roles[path.name]
    if 'v160_ecbl_room_q' in path.parts and path.name == 'my_optimizer.py':
        return '复用 v159 的 ECBL 房间，按 v067 动作价值追加局部搜索'
    if 'v055_topology_a_q' in path.parts:
        roles = {
            'cases.py': '冻结 Transformer 合法化输出及内部数据审计',
            'search.py': 'ECBL 前沿调度和拓扑候选在 A 后的验收',
            'policy.py': '训练动作支持掩码和有限步拟合 Q',
            'train.py': '反事实拓扑展开和真实 A 回报拟合',
            'audit.py': '同合法化初值、等预算调度对照和 A 耗时计入',
        }
        if path.name in roles:
            return roles[path.name]
    if path.name == 'RL_SEARCH_V7.md':
        return 'Transformer 合法化、拓扑调度和终局几何 A 的交接协议'
    if 'v054_context_a_ranker' in path.parts:
        roles = {
            'collection.py': '复用 CrossMenuEnvironment 与 45 维 Actor 特征，以 A Cost 标注拓扑候选',
            'train.py': '复用 v032 ContextRanker 和 raw 安全槽，在 1024 beam 上训练 A-Cost 排序',
            'evaluate.py': '冻结 holdout 上的原 ContextRanker 离线与端到端评价',
            'SELECTION.json': '1024 beam + context2 集成候选、复用关系与未公开验收边界',
        }
        if path.name in roles:
            return roles[path.name]
    if 'v053_topology_a_ranker' in path.parts:
        roles = {
            'collection.py': '自建 v011 拓扑候选池与 A 最终 Cost 标签采集',
            'ranker.py': '未复用已有 RL 的残差 MLP、线性模型和根安全门失败基线',
            'train.py': '自建拓扑 A-Cost 排序器训练与冻结验证',
            'evaluate.py': '自建排序器的新训练分片 holdout 评价',
            'RESULTS.md': '自建 MLP top-1 回退与 oracle 空间分析',
            'SELECTION.json': '自建排序器不采用并转向 v054 的决定',
        }
        if path.name in roles:
            return roles[path.name]
    if 'v052_legalize_topology_geometry_ab' in path.parts:
        roles = {
            'pipeline.py': 'Transformer 仅合法化、ECBL 拓扑筛选及两套最终几何器',
            'audit.py': '相同合法化/拓扑输入上的 v020 与 v048+v050 几何 A/B',
            'SELECTION.json': '最终几何选择、近等时预算与暂缓拓扑集成的决定',
        }
        if path.name in roles:
            return roles[path.name]
    if 'v051_v020_operator_q_finetune' in path.parts:
        roles = {
            'train.py': '从 v048 已选 Q 继续训练 v020 六邻域反事实转移',
            'audit.py': 'v020、v048 父策略与 v051 微调策略的同初值配对',
            'CHECKPOINTS.json': 'v020、父 Q、参考尺度与微调 Q 的角色和指纹',
            'SELECTION.json': '48 题内部证据与不替换 v040 默认入口的决定',
        }
        if path.name in roles:
            return roles[path.name]
    if 'v049_axis_slack_q' in path.parts:
        roles = {
            'lp.py': '单轴位置、共享尺寸与线长的稀疏 LP',
            'search.py': '单轴动作掩码、硬约束与参考无关质量验收',
            'cases.py': '内部审计分片及冻结 v020 合法初值',
            'policy.py': '横纵轴对称特征和拟合动作价值',
            'train.py': '真实训练目标的反事实转移与离线拟合 Q',
            'audit.py': '同初值固定顺序、一步模型及多步 Q 消融',
        }
        if path.name in roles:
            return roles[path.name]
    if 'v050_residual_contacts' in path.parts:
        roles = {
            'search.py': '贴边与分组接触面的自由区间、单块和双块重插入',
            'audit.py': '同 v020 初值下单独修复和 v039 后续修复的配对',
        }
        if path.name in roles:
            return roles[path.name]
    if path.name == 'RL_SEARCH_V6.md':
        return 'v020 残余贴边、分组、单轴精修及质量守卫'
    if 'v048_operator_q' in path.parts:
        roles = {
            'moves.py': '实际矩形的扫描线落位、交换、线长和软违反评分',
            'search.py': '固定 room LP 起点、邻域预算、状态转移及调度消融',
            'policy.py': '掩码算子价值网络及冻结权重加载',
            'cases.py': '受审计内部原始分片与 GroupFlow 初值',
            'rewards.py': '用训练分片参考尺度重算已采集的奖励',
            'train.py': '全可用邻域反事实回放与拟合 Q',
            'audit.py': '同初值的调度消融与旧 ECBL 搜索对照',
        }
        if path.name in roles:
            return roles[path.name]
    if path.name == 'RL_SEARCH_V5.md':
        return '实际矩形邻域、固定 room 初始 LP 和算子 Q 预算协议'
    if path.name == 'requirements-test.txt':
        return 'OSQP 0.6 compatibility dependency for legacy initial-placement tests'
    if 'v018_graph_ppo' in path.parts or 'v019_graph_advantage' in path.parts:
        roles={'train.py':'保留拓扑Actor职责、对齐实际搜索及最终尺寸评价的PPO训练',
            'inference.py':'原GuidedTopologyRefiner与新奖励权重元数据的严格加载',
            'rollout.py':'完整候选随机排序、原拓扑搜索规则与真实末端尺寸评价'}
        if path.name in roles:return roles[path.name]
    if 'v017_selection_ppo' in path.parts:
        roles={'features.py':'Grouping/MIB/边界及墙松弛统计与预算上下文',
            'policy.py':'94/178维选择Actor/Critic与严格新权重格式',
            'train.py':'纯PPO、监督热启动及热启动后PPO的整题留出训练',
            'search.py':'统一候选池、原始最佳保护和PPO真实精评调度'}
        if path.name in roles:return roles[path.name]
    if 'v016_work_control' in path.parts and path.name == 'model.py':
        return '计划LP预算条件树模型的角色与目标加载校验'
    if path.name in DESCRIPTIONS: return DESCRIPTIONS[path.name]
    if path.name.startswith('test_'): return '对应算法与接口的自动检查'
    if path.suffix == '.json': return '具名实验、审计或性能证据与指纹'
    if path.suffix == '.csv': return '具名实验或官方参考的逐例表'
    if path.name.startswith('environment-'): return '对应运行环境的固定依赖'
    if path.suffix == '.md': return '该主题的协议、来源、实施及复现说明'
    if path.suffix == '.py': return '该模块对应的数据、模型或几何实现'
    raise ValueError(f'Missing description: {path}')


def main():
    raw = subprocess.check_output(['git', '-c', 'core.quotepath=false', 'ls-files', '--cached', '--others',
                                   '--exclude-standard', '-z', '--', 'project'], cwd=ROOT)
    paths = sorted({Path(p.decode('utf-8')) for p in raw.split(b'\0') if p})
    tree = {}
    for path in paths:
        if not (ROOT/path).is_file(): continue
        node = tree
        for part in path.parts[1:-1]: node = node.setdefault(part, {})
        node[path.name] = path
    lines = ['project/']

    def visit(node, prefix):
        items = sorted(node.items(), key=lambda item: (not isinstance(item[1], dict), item[0]))
        for i, (name, child) in enumerate(items):
            last = i == len(items)-1; branch = '└── ' if last else '├── '
            if isinstance(child, dict):
                lines.append(prefix+branch+name+'/'); visit(child, prefix+('    ' if last else '│   '))
            else: lines.append(prefix+branch+name+'  '+describe(child))

    visit(tree, '')
    readme = PROJECT/'README.md'; content = readme.read_text(encoding='utf-8')
    start = content.index('```text\n')+len('```text\n'); end = content.index('\n```', start)
    content = content[:start]+'\n'.join(lines)+content[end:]
    readme.write_text(content, encoding='utf-8', newline='\n')
    print(f'Listed {len(paths)} files in project/README.md')


if __name__ == '__main__': main()
