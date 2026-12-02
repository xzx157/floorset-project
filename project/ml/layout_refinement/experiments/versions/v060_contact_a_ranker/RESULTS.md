# v060 一步排序的样本量与容量曲线

288 道训练题按规模划出 216 道拟合题、72 道门槛校准题。三档嵌套拟合题数为 72、144、216，实际提供 10、20、40 个首轮可用候选对。最大样本档只有 21 个正收益、9 个负收益、10 个平局。用同样的 22 个可部署前缀特征拟合 23 参数的岭回归和 193 参数的 MLP，冻结六组门槛及权重后评分。匹配菜单的贪心在 96 道内部验证题上的加权 Cost 为 1.216283479。[拟合和校准](runs/20261126_train_curve/summary.json) · [留出结果](runs/20261126_validation_96/summary.json)

| 拟合题数 | 有效候选对 | 岭回归比贪心 Cost | MLP 比贪心 Cost |
| --- | --- | --- | --- |
| 72 | 10 | +0.0350% | +0.0141% |
| 144 | 20 | +0.0350% | +0.0250% |
| 216 | 40 | +0.0350% | +0.0350% |

按训练校准选出的 MLP-72 在 96 题用了 3 次接触动作，加权 Cost 为 1.216454855，比贪心高 0.0141%，逐题 1 胜、92 平、3 负。其余四个无动作配置实际执行已计入菜单成本的原布局 A。两种容量在当前采样下均未显示随数据量增长而获得更低的校准后 Cost。学习曲线标注了真实候选对数，阴影是按题、规模分层的配对 95% 区间，生成图位于本地检查点的 `learning_curve.png`。

门槛消融复用六组冻结权重，只接受预测正收益。MLP-144 的事后最好观测为降低 0.0476%，95% 相对 Cost 差区间为 −0.1562% 至 +0.0123%。216 题时两种模型采用相同的七个动作，加权 Cost 均降低 0.0421%，区间为 −0.1514% 至 +0.0233%。结果支持保留为内部研究对照。现有菜单的第二步只给验证集额外提供 0.0273% 的事后收益，本轮按这项诊断验证到一步排序。[门槛消融](runs/20261126_validation_96/gate_ablation.json) · [两步上限](../v059_contact_a_oracle/RESULTS.md)

## 复现

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$root = 'project/ml/layout_refinement/experiments/versions'
$replay = "$root/v059_contact_a_oracle/checkpoints"
$base = "$root/v060_contact_a_ranker"
$module = 'project.ml.layout_refinement.experiments.versions.v060_contact_a_ranker'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
$models = "$base/checkpoints/ranker_$run"
& $python -B -X utf8 -m "$module.train" --training "$replay/20261126_train_288" --output $models
& $python -B -X utf8 -m "$module.evaluate" --models $models --validation "$replay/20261126_validation_96" --output "$base/runs/validation96_$run/summary.json" --figure "$models/learning_curve.png"
```

消融以 `dataclasses.replace(Ranker.load(path), threshold=0.)` 载入相同权重，并将各选择交给 `evaluate` 在同一 96 题回放进行评分。
