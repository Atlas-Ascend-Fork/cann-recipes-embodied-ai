# PointWorld 昇腾优化

[English](optimization.md) | 简体中文

`public` 和 `optimized` 均使用公开 DrivingSDK 的稀疏卷积、scatter、Hilbert 实现，
TorchNPU fusion attention 与 NpuFusedAdamW。公开 PTv3 M1 样例的分组规则与
PointWorld 不同，因此本样例保留 M2 字典序池化和序列化 patch 成员关系。
检查点加载器仅转换稀疏卷积权重的存储布局，其余参数严格加载。

优化配置包含以下改动：

- 每个点集仅生成一次 attention padding 映射；索引及其顺序不变时复用稀疏邻接映射。
- 推理时共享 DINO RoPE 表；训练时仅共享坐标网格，保留每个 block 独立的随机增强。
- 先投影 DINO token 网格，再向点采样。Small 检查点的采样通道从 4,096 降至 128。
  所有相机均不可见的有效点仍保留投影偏置，padding 点保持零值。
- 使用 TorchNPU 融合 AdamW 更新并合并指标读取，保留原始损失、优化器状态和全部指标。
- 使用设备算子计算相同 Huber 表达式。在本次 TorchNPU 2.7.1.post8 环境中，公开
  `HuberLoss` 的前向与反向会回退 CPU，优化路径避免该传输；组件测试对比表达式的值与导数。

Hilbert 包装保留固定 DrivingSDK 内核及其 32–512 launch block 范围。
序列化深度 1–16 来自上游 Morton 查找表的支持范围；xyz 三维各使用 `depth` 位，
因此 batch 前缀左移 `3 * depth` 位。机器人动作投影保留上游 FP32 计算，随后再组合嵌入。
这些说明用于解释来源与语义，不构成额外性能测量。

使用相同 batch 与检查点运行两个配置，预热后测量常驻 batch。
具体命令、数值比较与适用范围见[验证记录](../../common/docs/VALIDATION_zh.md)。
