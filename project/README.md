# Transformer约束芯片布局

基于Intel FloorSet与ICCAD2026 Problem C，输入面积、连线、引脚和放置约束，输出原编号矩形布局。第一阶段结合关系Transformer、连续优化、锥合法化、高精度QP和共享形状搜索；第二阶段独立保留，未接入正式结果。

最终版本 **v020_refined_reference**：公开100例全部硬合法、非负且坐标重评分一致，官方本地R=1分 **1.042542**，官方Alpha历史逐例时间参考 **0.739267**，完整solve合计95.56秒。参考分不是组织方榜单，0.7尚未达到。验证数据不参与神经训练或代理拟合；长期公开选择偏差与代理风险在说明中披露。

先读[最终设计与结果](docs/FINAL_REPORT.md)，再按[运行指南](GUIDE.md)复现；代码入口见[第一阶段文件说明](ml/initial_placement/README.md)。Git只保留核心代码、复现入口、维护测试及必要测评证据；原始数据、权重和完整正式输出留在服务器课程目录。克隆后需要另行取得匹配权重。

## 文件介绍

以下逐个列出当前版本的文件。官方根目录资料保持原样，项目改动限于project/。旧实验可从Git历史7a446fa追溯，当前不分发开发脚本和过期算法副本。

```text
project/
├── docs/
│   ├── evidence/
│   │   ├── CLEAN_SELECTION.json  原检查点复核来源
│   │   └── DATA_AUDIT.json  数据隔离审计摘要
│   ├── official/
│   │   ├── README.md  目录入口与文件说明
│   │   └── alpha_median_runtimes.csv  运行环境、来源或本目录说明
│   ├── FINAL_REPORT.md  最终设计、训练、约束、评分及局限的完整说明
│   ├── environment-a100.txt  运行环境、来源或本目录说明
│   └── environment-windows-cpu.txt  运行环境、来源或本目录说明
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   └── v020_refined_reference/
│   │   │   │       ├── alpha_reference/
│   │   │   │       │   ├── per_case.csv  100例原始指标、参考和分数
│   │   │   │       │   └── score_breakdown.json  完整公式项和时间贡献
│   │   │   │       ├── runs/
│   │   │   │       │   └── v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/
│   │   │   │       │       ├── config.json  正式配置和指纹
│   │   │   │       │       ├── diagnostics.json  官方线长/面积和约束诊断
│   │   │   │       │       └── summary.json  正式逐例成本与完整时间
│   │   │   │       ├── DESIGN.md  冻结设计原件
│   │   │   │       ├── INTERNAL_EVIDENCE.json  内部选型和代理训练摘要
│   │   │   │       ├── MODEL.json  原源码/校准/权重冻结指纹
│   │   │   │       ├── PROFILE.json  历史初始化/阶段计时
│   │   │   │       ├── PROXY_CALIBRATION.json  原校准与训练代理参数
│   │   │   │       ├── QUALITY_AUDIT.json  逐例阶段成本审计
│   │   │   │       ├── RESULTS.md  最终测量入口
│   │   │   │       ├── conic.py  位置/尺寸联合面积锥合法化
│   │   │   │       ├── contact_repair.py  短程分组接触修复
│   │   │   │       ├── continuous.py  中心/共享形状的连续优化
│   │   │   │       ├── geometry.py  共享形状、固定几何恢复和硬检查
│   │   │   │       ├── input.py  官方输入、模块/引脚/组token与关系编码
│   │   │   │       ├── kernels.py  线长、外框、软违反及关系内核
│   │   │   │       ├── legalize.py  候选生成、调度、筛选与合法化
│   │   │   │       ├── loss.py  原监督、几何课程和位移损失
│   │   │   │       ├── model.py  关系Transformer和预测头
│   │   │   │       ├── my_optimizer.py  官方MyOptimizer入口与完整第一阶段调度
│   │   │   │       ├── neighborhood.py  联合形状/位置精修及代理成本取舍
│   │   │   │       ├── output.py  中心、面积和共享形状解码
│   │   │   │       ├── polish.py  高精度固定形状QP
│   │   │   │       ├── proxy.py  输入特征和双参考成本预测
│   │   │   │       ├── scanline.py  编译扫描线候选
│   │   │   │       └── topology.py  分离DAG传递约简
│   │   │   └── INDEX.md  当前正式运行索引
│   │   ├── README.md  目录入口与文件说明
│   │   ├── fetch_transformer_data.py  固定原始数据下载和哈希
│   │   ├── train_transformer.py  单GPU训练和恢复
│   │   └── transformer_dataset.py  审计绑定及允许几何加载
│   ├── layout_refinement/
│   │   ├── README.md  目录入口与文件说明
│   │   ├── model.py  关系Transformer和预测头
│   │   └── train.py  运行环境、来源或本目录说明
│   └── README.md  目录入口与文件说明
├── scripts/
│   ├── audit_data_split.py  训练/验证共享几何审计
│   ├── experiment_store.py  冻结指纹、运行保存与索引
│   ├── fit_quality_proxies.py  仅训练集拟合双参考代理
│   ├── score_report.py  固定官方Alpha时间逐例重算
│   └── test_optimizer.py  原官方完整评测和坐标重评分
├── tests/
│   ├── test_data_split.py  对应功能的测试
│   ├── test_experiment_store.py  对应功能的测试
│   ├── test_final_geometry.py  对应功能的测试
│   ├── test_groupflow.py  对应功能的测试
│   └── test_transformer.py  对应功能的测试
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   └── v002_groupflow/
│   │   │       ├── runs/
│   │   │       │   └── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │       │       ├── config.json  正式配置和指纹
│   │   │       │       ├── diagnostics.json  官方线长/面积和约束诊断
│   │   │       │       └── summary.json  正式逐例成本与完整时间
│   │   │       ├── DESIGN.md  冻结设计原件
│   │   │       └── my_optimizer.py  官方MyOptimizer入口与完整第一阶段调度
│   │   ├── INDEX.md  当前正式运行索引
│   │   └── README.md  目录入口与文件说明
│   └── README.md  目录入口与文件说明
├── .gitattributes  冻结源码及证据的原始字节保护
├── .gitignore  大文件和生成物忽略规则
├── AGENTS.md  项目协作与不可变版本约定
├── GUIDE.md  环境、权重、评测与训练复现
└── README.md  目录入口与文件说明
```
