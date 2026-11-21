# 高精度锥QP与共享形状搜索

原v008固定形状QP采用OSQP墙钟截止，部分输出在接触/边界容差附近，导致不同运行软罚不稳定。本版保留相同QP目标、约束和参考值无关接收，改用Clarabel内点锥QP，最多4次，每次80个内点迭代、0.5秒原生安全限；只处理Solved/AlmostSolved解，不采用时间截止的中间解。原传入budget仅保留诊断，不再限制这4次；完整时间全部计入solve。

之后运行v012位置/共享形状邻域，追加软预算0.004*N秒。以高精度最终几何检查和实际软违反数决定接收，质量保护不含时间，不保证独立运行的旧版有限时QP结果或全局最优。原始Transformer第10轮权重与200训练例校准不变，无新增梯度；公开数据不参与模型拟合，第二阶段不改。

## 文件介绍

input.py、model.py、output.py、loss.py分别为原编码/Transformer/解码/训练损失；my_optimizer.py为官方入口。continuous.py、geometry.py、conic.py、topology.py、kernels.py、scanline.py、legalize.py、contact_repair.py沿用原候选生成和硬检查；polish.py实现本版精确锥QP及原保护；neighborhood.py沿用v012共享形状精修。PROXY_CALIBRATION.json为原校准；MODEL.json、INTERNAL_EVIDENCE.json、RESULTS.md和runs/保存冻结、内部依据、正式结果及记录。

修正v018原型的Clarabel返回x为Python列表的接口错误，转换为NumPy后再重排。v018失败记录保留，不作为质量结果。
