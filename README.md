# federated-graph-learning-toy

`federated-graph-learning-toy` 是一个面向联邦图学习入门教学的轻量级实验工程。项目通过合成图数据模拟多个机构分别持有局部子图的场景，并用简化版 FedAvg 流程聚合多个客户端的 GCN 模型参数，用于帮助学生理解联邦学习与图机器学习结合时的基本流程。

本项目不是生产级联邦图学习系统，不涉及真实网络通信、隐私攻击防护、跨机构身份管理或复杂图对齐，仅用于课堂讲解、原理验证和动手实验。

## 1. 项目简介

在很多真实场景中，图数据可能分布在不同机构中。例如，不同医院分别持有患者关系子图，不同企业分别持有交易网络子图，不同部门分别持有局部业务关系图。直接集中这些图数据可能受到隐私、合规或数据主权限制。

本项目用一个小型合成图模拟这种情况：

1. 先构造一个完整图；
2. 将图节点划分给多个客户端；
3. 每个客户端只访问自己的局部子图；
4. 客户端在本地训练 GCN；
5. 服务端对模型参数进行 FedAvg 聚合；
6. 将联邦训练结果与集中式训练结果进行简单对比。

## 2. 教学目标

完成本实验后，学生应能够理解：

- 图神经网络中邻接矩阵、节点特征、节点标签的基本作用；
- GCN 如何通过邻居聚合学习节点表示；
- 图数据在多方场景下如何被拆分为局部子图；
- 联邦学习中的客户端训练、服务端聚合、全局模型更新流程；
- 联邦图学习与集中式图学习在数据可见性上的差异；
- 子图数量、子图边缺失、训练轮次对模型效果的影响。

## 3. 项目结构

```text
federated-graph-learning-toy/
├── README.md
├── requirements.txt
├── config.py
├── data_utils.py
├── graph_partition.py
├── gcn.py
├── client.py
├── server.py
├── train_fed_graph.py
├── compare_centralized.py
├── plot_results.py
├── results/
│   └── .gitkeep
├── figures/
│   └── .gitkeep
└── .gitignore
```

## 4. 快速开始

安装依赖：

```bash
pip install -r requirements.txt
```

运行联邦图学习实验：

```bash
python train_fed_graph.py
```

运行集中式 GCN 对比实验：

```bash
python compare_centralized.py
```

绘制联邦训练曲线：

```bash
python plot_results.py
```

## 5. 实验原理

本项目采用一个简化的联邦图学习流程。

首先，系统生成一个带有社区结构的图。每个节点包含特征向量和类别标签。随后，图被划分为多个局部子图，每个客户端只能访问自己的节点、节点特征、节点标签以及局部邻接关系。

每轮训练包括三个步骤：

1. 服务端下发当前全局 GCN 模型参数；
2. 每个客户端基于本地子图训练若干轮；
3. 服务端收集客户端模型参数并进行加权平均。

服务端聚合公式为：

```text
W_global = sum_k (n_k / n_total) * W_k
```

其中，`W_k` 表示第 `k` 个客户端的模型参数，`n_k` 表示该客户端参与训练的节点数量。

## 6. 运行结果

运行 `train_fed_graph.py` 后，程序会输出每轮全局模型在完整测试图上的准确率，并将结果保存到：

```text
results/fed_graph_history.csv
```

运行 `compare_centralized.py` 后，程序会输出集中式 GCN 的训练结果，并将结果保存到：

```text
results/centralized_history.csv
```

运行 `plot_results.py` 后，会生成训练曲线图：

```text
figures/fed_graph_accuracy.png
```

## 7. 适用范围

本项目适合用于以下教学场景：

- 联邦学习课程中的图数据扩展案例；
- 图机器学习课程中的分布式图学习案例；
- 隐私计算课程中的跨机构图数据协同建模演示；
- 本科生、研究生课堂实验、课程设计或原理验证。

本项目为教学示例工程，主要用于说明基本流程。真实联邦图学习系统还需要考虑通信协议、隐私攻击防护、安全聚合、跨方节点对齐、动态图处理、异构图结构、权限控制和审计机制等问题。

## 8. 项目声明

**Project Name:** federated-graph-learning-toy  
**Project Authors:** Zhi Li, Tianxin Liu, Bingbin Ye  
**Affiliation:** College of Cyber Security, Jinan University  
**作者单位：** 暨南大学网络空间安全学院

This project is developed as a lightweight teaching and hands-on learning tool for understanding the basic workflow of federated graph learning with local GCN training and server-side model aggregation. It is intended for undergraduate and graduate students to conduct simple verification experiments on federated learning and graph machine learning principles.
