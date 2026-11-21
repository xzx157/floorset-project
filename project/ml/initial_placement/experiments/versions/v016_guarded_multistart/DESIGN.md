# 有保护多起点与共享形状搜索

保留v008完整求解和QP。若原生成只搜索一个起点，且仍有可移动软违反或输入代理质量高于固有软罚下限的1.04倍，则额外搜索17/41两个固定起点，最多2个CPU搜索线程。每个候选先沿用原严格分组/边界及面积锥机制，保留原始v008结果。

额外候选按输入质量代理预排序最多四个，再分别进行原接触平移修复和0.0004*N秒固定形状QP。只接受参考值无关倍率保护通过者；之后执行v012共享形状邻域，软预算0.004*N秒。原核心多起点是固定迭代数，完整实际时间均计入solve，不承诺时间总分单调。

无新增梯度，原第10轮Transformer权重和200训练例校准不变；没有使用公开标签、逐例参考值或Alpha时间表生成候选。全局最优未证明，第二阶段不变。

## 文件介绍

沿用input.py（输入）、model.py（Transformer）、output.py（输出）、loss.py（原损失）、continuous.py（连续候选）、geometry.py（共享形状/硬检查）、conic.py（原面积锥）、topology.py（分离DAG）、kernels.py（指标）、scanline.py（扫描线）、contact_repair.py（接触修复）、polish.py（原保护QP）与neighborhood.py（v012联合形状精修）。legalize.py新增显式起点和候选返回接口，默认行为保留v008；multistart.py筛选额外起点并保护接收；my_optimizer.py为官方入口。PROXY_CALIBRATION.json为原校准；MODEL.json、INTERNAL_EVIDENCE.json、RESULTS.md与runs/分别保存冻结、内部证据、结果和验收记录。
