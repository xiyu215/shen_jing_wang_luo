# shen_jing_wang_luo

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

使用 [dezero](https://github.com/oreilly-japan/deep-learning-from-scratch-3) 学习神经网络基础与**基于神经网络的 Q-Learning（QNet）** 的练习仓库，涵盖从线性回归、两层非线性拟合到 3×4 网格世界强化学习的递进实验。

## 文件说明

| 文件 / 目录 | 说明 |
| --- | --- |
| `dezero3.py` | 使用 `dezero.Variable` 手写线性回归（拟合 `y = 5 + 2x + noise`），演示前向计算、均方误差损失与手动梯度下降 |
| `1.py` | 使用 `Model` 与 `optimizers.SGD` 构建两层全连接网络 `TwoLayerNet`（10 维 Sigmoid 隐藏层），拟合正弦曲线 `sin(2πx)` |
| `q_learning_nn.py` | 在 3×4 `GridWorld` 中用神经网络近似 Q 函数：将状态 `(y, x)` 编码为 12 维独热向量，输入两层 `QNet`（100 → 4，ReLU），训练 1000 回合后绘制损失曲线并渲染 Q 值与最优策略 |
| `common/` | 3×4 网格世界环境（`gridworld.py`）、价值与 Q 值可视化渲染器（`gridworld_render.py`）及辅助函数（`utils.py`） |

## 运行

```bash
uv sync
uv run q_learning_nn.py
```

也可以单独运行基础神经网络练习脚本：

```bash
uv run dezero3.py
uv run 1.py
```

## 环境依赖

| 依赖 | 版本 |
| --- | --- |
| Python | >= 3.13 |
| dezero | >= 0.0.13 |
| numpy | >= 2.5.5 |
| matplotlib | >= 3.11.2 |
