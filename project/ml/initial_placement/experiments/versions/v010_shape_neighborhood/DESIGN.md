# 第一阶段位置、共享形状与约束邻域搜索

基于v008，保留完整候选生成与质量保护精修；增加位置/共享形状联合SOCP邻域。使用真实可移动外框、面积下界锥和局部面积上界椭圆，按输入约束共享形状并恢复固定几何。

线长使用输入连线计算的精确L1值及支撑平面束，候选实际线长与硬几何独立复查。目标在补齐边界/分组、减小线长和减小外框之间轮换；保持已有满足的边界与分组连接。拓扑邻域包括当前分离、有边界角色的分离，以及对角分离的另一合法方向。

所有新增候选只在参考值无关质量倍率保护通过后接受。未使用官方参考布局、线长、面积或Alpha时间表生成候选。内部筛选不更新神经梯度，公开数据只在冻结后整体验收；参考估分与组织方榜单分区分。主Transformer权重与v008相同，第二阶段不变。

外层软预算0.004*N秒，最多8个邻域，每个最多6次线长支撑平面求解；单次SOCP原生安全时限至少0.01秒、至多剩余预算，构造和输出检查仍计入solve，可能小幅超时。只保证接受候选质量/软罚不增加，不保证含时间总分，也未证明全局最优。

## 文件介绍

本目录沿用v008的input.py、model.py、output.py、loss.py、my_optimizer.py、continuous.py、geometry.py、conic.py、topology.py、kernels.py、scanline.py、legalize.py、contact_repair.py与polish.py。新增neighborhood.py实现共享形状SOCP、线长支撑平面与邻域选择。PROXY_CALIBRATION.json为原训练200例校准；MODEL.json冻结源文件与原权重指纹；INTERNAL_EVIDENCE.json保留内部对照；RESULTS.md记录正式结果；runs/保存配置、摘要、诊断，原始坐标和完整结果仅服务器保留。
