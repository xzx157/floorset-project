# 最终模型权重

[下载v020 checkpoint](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)。model.pt共219,389,084字节（约209.23 MiB），是与公开100例验收完全相同的原第10轮权重，没有重新训练、转换或修改。包含54,829,419参数的关系Transformer及架构配置。

仓库目前需要GitHub访问权限；请登录有权限的账户下载Release附件。权重通过Release分发，不进入普通Git文件历史。

## 安装与校验

从Release下载model.pt，放到仓库根目录下：

```text
project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt
```

SHA-256：

```text
eace4c2dc2c0c8a4d35ee963f998f023dd473324d460ed7d78315d9243af4b27
```

Windows可用Get-FileHash -Algorithm SHA256校验，Linux可用sha256sum校验；数值必须与CHECKPOINT.json及MODEL.json一致。若使用已登录的GitHub CLI，可运行：

```bash
gh release download v020-checkpoint --repo xzx157/floorset-project --pattern model.pt \
  --dir project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints
```

随后按[运行指南](../../../../../GUIDE.md)安装环境，并以本目录my_optimizer.py作为官方求解入口。程序使用torch.load(...,weights_only=True)加载config和model，恢复网络参数。无需再次训练。

PROXY_CALIBRATION.json中的两个参考成本回归也属于最终推理所需参数，随源码一同提供，不能用其他版本替换。该权重仅对应v020完整公开结果：本地1.042542，历史Alpha时间参考0.739267。它不包含第二阶段PPO/v032所需npz模型，也不将第二阶段研究结果当作本权重的成绩。

## 文件介绍

| 文件 | 作用 |
|---|---|
| CHECKPOINT.md | 下载、安装、校验和适用范围 |
| CHECKPOINT.json | 资产URL、字节数、SHA、架构和成绩口径 |
| checkpoints/model.pt | Release下载的实际神经权重，本地忽略Git |
| MODEL.json | 原始验收源码/校准/权重指纹 |
| PROXY_CALIBRATION.json | 最终推理使用的双参考回归参数 |
| Release中的SHA256SUMS | 下载附件的校验值 |
