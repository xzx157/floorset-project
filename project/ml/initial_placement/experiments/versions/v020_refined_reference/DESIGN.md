# 高精度QP与训练代理引导的质量搜索

沿用v008完整求解和有保护QP，联合形状搜索改自v012。新增线长/面积参考值岭回归，仅原Transformer输出和solve输入派生的16维特征进入模型。原训练分片固定3000例拟合，两模型共用训练均值/尺度；1024个干净内部样例只验证，无梯度和回归拟合。

原参考无关保护会拒绝所有同软违反率的线长/面积取舍，即便一项远低于官方参考仍会拒绝。因此本版允许在代理预测有余量时，用余量换取另一项下降：线长余量上限为预测参考的96%，面积为98.5%。使用预测线长98%、面积99.5%作保守评分，只有预测成本下降至少0.0005且软违反数不增加时才可接受保护范围外候选。

这一接收条件有代理估计风险，不再保证官方本地逐例不退化；硬条件仍逐例实际检查。记录每次风险接收、真实输入指标和倍率上界。所有中间优化/预测在solve内计时，追加软预算0.006*N秒。未使用公开参考值或时间表生成候选，第二阶段不变；全局最优未证明。

## 文件介绍

input.py、model.py、output.py、loss.py保留原Transformer编码/网络/解码/损失；my_optimizer.py为官方入口，额外传原始神经输出给neighborhood.py。continuous.py、geometry.py、conic.py、topology.py、kernels.py、scanline.py、legalize.py、contact_repair.py、polish.py为原候选及保护精修。neighborhood.py实现代理余量与共享形状搜索，proxy.py提取16维特征并预测参考。PROXY_CALIBRATION.json保存两个训练拟合模型和验证误差；MODEL.json保存冻结，INTERNAL_EVIDENCE.json保存内部选型，RESULTS.md记录采用/拒绝，runs/保存验收。

结合v019高精度Clarabel QP：最多4次，每次80迭代/0.5秒原生安全限，放弃原OSQP墙钟中间解；传入旧budget只诊断，全部实际时间计入solve。代理参数逐字节复用v017原3000训练例拟合结果，无再次拟合。源代码与校准冻结后，先在新的干净内部样例做完整求解比较，之后再公开验收。
