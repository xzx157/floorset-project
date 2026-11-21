# 共享形状与选择性软约束修复

沿用v008的完整Transformer求解和有保护QP，联合位置/共享形状SOCP改自v012。保持精确面积锥、真实可移动外框、已满足边界与现有分组连接；线长由输入连线的L1支撑平面束近似求解，候选按实际线长、外框、软违反和硬条件复查。

不同于一次强制所有软约束，先尝试全严格邻域和纯几何邻域，再单独修复至多两个Boundary模块及两个未接触的分组树边，最后改变对角分离方向和继续几何精修。选择性修复只为一个软违反预留几何增长，其余靠参考值无关质量保护决定接收。严格面积锥不可行时，仅针对选择性目标尝试先找宽高比再恢复面积，放宽解不输出。

新增总软预算0.007*N秒；每邻域软上限max(0.025,0.0018*N)秒，最多6次线长支撑平面。构造和检查都计入solve，可能略超软限。无新增梯度训练，原第10轮权重不变，第二阶段不改；公开数据不进入拟合或算法选型，冻结后整体验收。质量保护不涵盖额外时间，不证明全局最优。

## 文件介绍

input.py为约束编码，model.py为关系Transformer，output.py为共享形状解码，loss.py为原训练目标；my_optimizer.py为官方入口；continuous.py与conic.py为原连续候选和面积锥合法化；geometry.py提供形状共享与硬检查，topology.py约简分离DAG；kernels.py计算质量与关系，scanline.py保留编译扫描线；legalize.py调度原候选，contact_repair.py短程平移修复，polish.py保留v008有保护QP；neighborhood.py实现本版选择性共享形状邻域。PROXY_CALIBRATION.json为原训练200例校准；MODEL.json冻结指纹，INTERNAL_EVIDENCE.json保存内部对照与选择，RESULTS.md记录完整验收；runs/保存配置、摘要、诊断，完整坐标/结果/日志仅服务器。
