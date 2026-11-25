# GroupFlow 固定拓扑尺寸搜索

用 GroupFlow 生成初值，在其 ECBL 拓扑上调用 v006 尺寸搜索。尺寸评价预算 2 秒，保留原五次试探、最多 512 个额外提案和总计至多 16 次位置 LP。温度固定为 `1e-9`，在本轮内部验证中相当于按解码布局的代理代价做大范围贪心搜索。保留初值与候选中代理代价最低的合法布局。

配置来自相同初值、尺寸预算和 LP 上限下的内部验证，不需要策略权重。官方公开验证以固定配置验收。完整 solve 计时包含 GroupFlow、ECBL 编码及尺寸与位置优化。[尺寸搜索与消融结果](../../../../ml/layout_refinement/experiments/versions/v006_annealed_sizing/RESULTS.md)

从仓库根目录运行基本公开验证。

```powershell
& '.\project\.venv\Scripts\python.exe' -B -X utf8 project/scripts/test_optimizer.py --optimizer project/traditional/experiments/versions/v003_groupflow_sizing/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```
