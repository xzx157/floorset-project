# v026 local Actor multi-slot allocation

本版保持 v023 pairwise 监督 Actor、图搜索控制和候选评价不变，只改变最终六个精评名额的分配：

```text
slot 1: raw 5 + Actor 1
slot 2: raw 4 + Actor 2
slot 3: raw 3 + Actor 3
```

Actor 名额从 raw 排名前 24 的不同几何中按局部 prior 选取。

目标是判断当前监督 Actor 是否因为最终只有一个名额而被截断。

全程不使用 GroupFlow。
