# v002：固定 room 内的 block 位置 LP

## 修正的模型

上游给定模块尺寸，并完成拓扑/CBL 解码后，所有 room 的位置、宽高、外框和 block→room 映射均已确定。LP 只优化实际 block 在所属 room 内的横纵偏移，不再把 room、外框或模块尺寸作为变量。v001 的外框面积线性化和 LP 内部 z 候选循环从当前入口移除，原版本源码和验证记录保留。

当前仓库尚无 CBL 编解码器，因此本版本显式接收 `FixedRooms`，不从分离 DAG 或初始 block 矩形猜测 room。上游改变拓扑或 z 后，须重新解码并传入新的 `FixedRooms`。CBL 编解码本身不属于本次位置 LP 的实现。

## 输入与硬条件

`fixed_rooms/v1` 包含 `rooms[R,4]`（room 的实际 x/y/w/h）、`block_to_room[N]`、`block_sizes[N,2]` 和可选的固定 `frame[4]`。省略 frame 时从 rooms 计算；一个 room 最多分配一个 block，未分配的 room 表示空房间。rooms 必须在固定外框内、不相互重叠并覆盖整个矩形外框。空 room 可退化为零宽或零高，分配有 block 的 room 必须能容纳正尺寸 block。

对 block i 所属的 room `(X,Y,W,H)`，唯一的位置变量是 `(u_i,v_i)`：

```text
x_i = X + u_i,  0 <= u_i <= W - w_i
y_i = Y + v_i,  0 <= v_i <= H - h_i
```

预放置模块对应偏移固定为输入指定值；给定宽高保持逐值不变。若 block 放不进 room、固定几何与给定尺寸冲突，或预放置坐标在所属 room 外，返回不可行，禁止扩大/移动 room、换 room 或改变尺寸。LP 输出还须独立检查实际硬约束、给定尺寸和 room 内包含关系。

## LP 目标与实际评价

LP 精确表达加权中心曼哈顿线长；Boundary 使用到固定 room 外框的距离代理，Grouping 只对同组且 room 共享正长度边的候选建立最小生成森林，惩罚法向间隙和切向分离。非相邻 room 的 block 不尝试跨越 room 接触。MIB 在尺寸给定后为常数，不进入位置 LP。

```text
min 0.5*wire/Wref + gap_weight*(boundary_gaps + group_gaps)/S
    + movement_weight*sum(abs(offset - reference_offset))/S
```

没有任何面积项、外框变量或尺寸变量。使用现有固定依赖 SciPy 1.11.4 / HiGHS dual simplex，每次几何调用最多一个 LP，原生两线程和剩余时间限制保持有效。

最终仍复用输入可得的 `InputObjective` 以及实际 block 的 Boundary/Grouping/MIB 统计。固定 room 外框不应代替官方实际 block 外接框；外侧 room 有空余时，实际 block 外接框仍可能随 room 内移动改变，所以这部分只在候选评价时如实计算，不能宣称其恒定。Boundary 距离代理也不代替实际违反检测。

若 warm start 满足当前 rooms 和给定尺寸，纳入最佳缓存；否则只作为位置参考，不可作为本次成功结果。原生超时或错误返回 `layout=None`，调用方保留旧状态。调用方输入只读；结果记录固定 room 的 SHA-256、固定外框、实际指标和预算。

## 接口与验证

公共 `geometry.py` 切换至本版本，位置参数改为明确的 `rooms`；纯分离 DAG、`None` 和旧 `max_shape_trials` 配置不再被当作固定 room 输入。共享协议升级 v2，官方 solve 接口和第一阶段代码不变。原 v001 测试改为显式导入原版本，测试逻辑及其历史验证 JSON 不改写。

新检查覆盖：固定 room/外框/尺寸不可变、room 内非零余量、无余量时不能平移、给定尺寸不适配、预放置越界、映射与空 room、真实软违反、LP 不含面积目标、两线程/限时、失败回退。另在 21/70/120 模块合成 room 网格上验证；不读取真实公开样例或模型权重。

验证记录见本版本 `VALIDATION.json`，后续不覆盖；算法修改须建立下一版本。

## 本次结果与复现

Python 3.10.11、NumPy 1.23.5、SciPy 1.11.4、Shapely 2.1.2，Windows CPU。23 项固定 room 检查加原 v001 的 30 项回归共 53 项全部通过，无跳过。固定 room 合成运行均保持硬合法、给定宽高不变、room 分区不变，输入代理成本不增加；每例只求一个 LP。

| 合成实际模块数 | 函数耗时（秒） |
|---|---:|
| 21 | 0.005816 |
| 70 | 0.015165 |
| 120 | 0.024010 |

计时只覆盖 `optimize_geometry`，不含上游 CBL 解码、`FixedRooms` 对象预构建或首次导入；不代表完整 solve 时间。合成任务的 room 余量和可行域与 v001 的任务不同，不作跨版本质量或加速比结论。没有读取官方公开样例或训练标签。

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.validate --output project/ml/layout_refinement/experiments/versions/v002_fixed_rooms/runs/<新运行>/validation.json
```

验证脚本拒绝覆盖已有文件，记录当前源码、复用的 v001 依赖、公共入口和测试的 SHA-256。原 v001 源码及其 `VALIDATION.json` 原样保留；历史记录中的共享入口/测试指纹描述的是当时版本，不改写成当前值。
