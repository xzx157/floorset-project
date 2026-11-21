# Transformer方向引导的候选组合与共享形状精修

保持v008完整初始求解、原Transformer权重和有保护QP；额外将神经网络原始中心/共享形状及方向/接触预测直接送入三轮面积锥投影。分离方向加入0.08倍方向logit差，仅在成环时回退到几何方向。神经候选按严格分组+边界、松分组+严格边界、全软三档尝试，始终检查非负、面积和固定/预放置。

新增候选与原结果比较，只在参考值无关质量倍率不超过1且有实际改善时接受。随后使用v012的位置/共享形状SOCP精修。额外总软预算0.012*N秒，其中神经候选上限0.003*N，剩余归联合精修；所有实际工作计入solve，构造可能超出软限。

本版不进行新梯度训练；新增收益必须来自更充分使用原Transformer预测和联合几何搜索。公开数据和参考值不进入求解算法，第二阶段不变。只保证几何质量/软罚保护，不保证含时间总分或全局最优。

## 文件介绍

沿用v008的input.py（编码）、model.py（关系Transformer）、output.py（解码）、loss.py（原损失）、continuous.py（连续优化）、geometry.py（形状和硬检查）、conic.py（原合法化）、topology.py（DAG约简）、kernels.py（指标）、scanline.py（扫描线）、legalize.py（原候选调度）、contact_repair.py（短程接触）、polish.py（原有保护QP）。my_optimizer.py为官方入口；neural_conic.py为方向预测引导的面积锥投影；neural_candidates.py为新增神经候选及参考无关接收；neighborhood.py沿用v012联合形状搜索。PROXY_CALIBRATION.json为原200个训练例校准。MODEL.json冻结指纹，INTERNAL_EVIDENCE.json保存内部选择，RESULTS.md公布结果，runs/保存验收记录。
