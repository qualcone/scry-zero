<div align="center">

<img src="./assets/banner.jpg" alt="ScryZero — Watcher A20 AI" width="100%" />

# ScryZero

**《杀戮尖塔》观者（Watcher）进阶 20（A20）纯神经网络强化学习 AI**

[![Win Rate](https://img.shields.io/badge/A20_Win_Rate-88.35%25_(4000--Seed)-brightgreen)](#核心基准成绩)
[![Pass@8](https://img.shields.io/badge/Pass%408-99.2%25-blue)](#核心基准成绩)
[![Search](https://img.shields.io/badge/Tree_Search-None_(Single_Forward)-orange)](#技术架构亮点)
[![Params](https://img.shields.io/badge/Parameters-15.31M-purple)](#技术架构亮点)
[![Live Mod](https://img.shields.io/badge/Slay_the_Spire-Live_Assistant_Mod-red)](#实机游戏联动mod)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

*Scry（预见） × Zero（从零学习） · 无需 MCTS 树搜索 · 单步毫秒级直出*

<!-- 英文版定稿后开启： [English](./README_en.md) | **简体中文** -->

</div>

---

## 项目简介

**ScryZero** 是一个完全由深度强化学习端到端训练出的《杀戮尖塔（Slay the Spire）》**观者（Watcher）A20** 智能体。

模型参数量仅 **15.31M**，在**不使用任何 MCTS 树搜索或人工战斗/构筑规则兜底**的前提下，单次前向推理直接输出全局最优动作，完整涵盖：
- **宏观构筑**：涅奥（Neow）开局、路线规划、卡牌三选一、商店买卖与删牌、营火升级/休息、随机事件（注：翻牌事件 Match & Keep 由 `matchkeep.py` 辅助记忆已翻开牌位，并调用策略网络自身打分决定是否凑对保留）、Boss 遗物抉择。
- **微观战斗**：姿态切换（平静 / 愤怒 / 神格）、预见（Scry）、保留（Retain）、药水使用与替换、斩杀计算、以及 A20 第三幕双 Boss 应对。

> **开源说明**：本仓库开源模型架构、评估脚本、训练框架源码、实机联动桥接与游戏内助手 Mod，并在 Releases 中提供**纯 EMA 推理权重**（不包含私有训练配置文件与原始优化器状态）。

---

## 核心基准成绩

评估在**严格隔离的固定随机种子**上以**确定性贪心策略（Greedy, `argmax`）**完成（训练种子均 $\ge 10^9$，零重叠）。

| 指标 | 实测数值 | 说明 |
| :--- | :---: | :--- |
| **A20 胜率（Greedy，标准固定种子）** | **88.1%** (`1..2000`，均层 `49.46`) | 较 `v0.1.0`（`85.5%`）提升 **`+2.6%`**，进第三幕 `92.2%` |
| **A20 胜率（Greedy，全新随机种子）** | **88.6%** (`2,000 局`，均层 `49.42`) | 与 `1..2000` 及训练集完全隔离，进第三幕 `92.4%` |
| **合计 4,000 隔离种子平均胜率** | **88.35%** | 纯单步策略网络直出，无 MCTS 搜索 |
| **Pass@8（同种子推演）** | **99.2%** | 同种子 8 次采样可解率（Pass@16 达 `99.7%`） |

> *评估权重对应 Releases `v0.2.0` 中的纯 EMA 推理权重 `scryzero_watcher_5744M_ema.pt`（5.74B 步，FP16，29.28 MB，含 `shop_head` 商店专用头；`v0.1.0` `5315M` 历史基线为 `85.5%`）。*

---

## 快速上手

### 1. 环境准备

要求 **Python >= 3.10**、**PyTorch >= 2.4.0**（训练侧使用了 `torch.compile` 融合、BF16 与 Muon 优化器；Windows 实机联动和推理默认走 eager 模式，无需 Triton）：

```bash
git clone https://github.com/qualcone/scry-zero.git
cd scry-zero
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 推荐先按本机 CUDA/CPU 环境安装对应版本的 PyTorch >= 2.4（https://pytorch.org/get-started/locally/）
pip install -r requirements.txt
# 或以可编辑包方式安装（训练额外加 [train] 安装 tensorboard）：
# pip install -e .
# pip install -e ".[train]"
```

### 2. 下载 EMA 推理权重

从本仓库的 [Releases](../../releases) 下载最新的纯 EMA 推理权重（如 `v0.2.0` 的 `scryzero_watcher_5744M_ema.pt`），放入 `weights/` 目录。

### 3. 复现固定种子确定性评估

配置好 `sts_env`（基于 [qualcone/sts_lightspeed](https://github.com/qualcone/sts_lightspeed) 的 C++ 模拟器绑定）后，运行：

```bash
python -m sts1ai.evaluate --ckpt weights/scryzero_watcher_5744M_ema.pt --games 2000 --asc 20 --greedy
```

---

## 实机游戏联动（Mod）

仓库内置了面向 Steam 正版《杀戮尖塔》的游戏内辅助 Mod（`mod/STS1AILiveAssistant.jar`），可在游玩时实时给出 AI 推荐动作与胜率评估，或接管自动打牌。

- **Mod 目录**：`mod/`（包含 Java 源码、`ModTheSpire.json`、构建脚本及预编译的 `STS1AILiveAssistant.jar`）
- **Python 桥接入口**：`sts1ai/live/play.py`、`sts1ai/live/relay.py`
- **完整安装与联动说明**：详见 [mod/说明.txt](mod/说明.txt) 及 [mod/WORKSHOP_README.txt](mod/WORKSHOP_README.txt)

基本流程：
1. 安装 **ModTheSpire**、**BaseMod** 与 **CommunicationMod**；
2. 将 `mod/STS1AILiveAssistant.jar` 放入游戏的 `mods/` 目录并启用；
3. 启动推理服务连接模型 EMA 权重，进入观者对局即可实时联动。

---

## 技术架构亮点

```mermaid
flowchart LR
    S["游戏状态<br/>全局标量 + 卡牌/怪物/遗物 Token"] --> ENC["Tokenized Transformer<br/>5层 · d=256 · Pre-Wo Head Gate + Post-Wo Gate"]
    ENC --> ACT["多头动作空间<br/>手牌-目标配对 / 选牌指针 / 路线 / 商店 / 遗物 / 涅奥"]
    ENC --> CRIT["分布式 Critic<br/>HL-Gauss 101-Bin 分类期望"]
    ACT --> RL["训练算法<br/>Decoupled PPO + DAPO Clip-Higher<br/>CRN 整局 RLOO (构筑) + 致死战定向 SIL (战斗)"]
    CRIT --> RL
```

1. **Tokenized Transformer + 双门控注意力**：
   - 将手牌、抽牌堆、弃牌堆、怪物（含意图与状态）及候选选项统一编码为变长 Token 序列；
   - 引入零初始化 **Pre-$W_O$ Headwise Attention Gate** 与 **Post-$W_O$ Channel Gate**，在不破坏预训练表征的前提下动态抑制注意力汇聚头；
   - 选牌、抓牌、升级、商店、营火、涅奥均采用对称候选编码与指针头（Pointer Head），天然泛化至任意卡组组合。
2. **HL-Gauss 分布式价值头（Stop Regressing）**：
   - 使用 101 个固定分箱的交叉熵分布拟合长期回报，相比传统 MSE 价值回归，在《杀戮尖塔》这种高方差、多峰结局环境中显著更稳。
3. **Decoupled PPO + DAPO Clip-Higher**：
   - 分离战斗与宏观的采样温度及探索策略，结合截断重要性采样（ISW）与非对称 Clip 上界，兼顾探索广度与策略稳定。
4. **构筑与战斗双轨优化**：
   - **构筑侧（CRN 整局 RLOO）**：同种子 8 路并行完整轨迹，用最新 Critic 重算新鲜 $V(s)$，将第三幕终局胜负的相对优势（不除组内标准差）直接穿透回第一、二幕宏观选牌与路线决策；
   - **战斗侧（致死战定向 SIL）**：针对贪心评估中失败的种子进行同种子重跑，仅截取并学习成功打赢原致死战斗的局部正样本操作，避免污染宏观构筑熵。
5. **极致工程吞吐**：
   - 底层基于全 C++ 模拟器与异步双缓冲采集，结合 `torch.compile` 紧凑块融合（Plan F），单张工作站 GPU 可达 **~10,000 steps/sec**。

---

## 仓库目录结构

```text
scry-zero/
├── README.md                  # 项目主页
├── LICENSE                    # MIT 开源协议
├── pyproject.toml             # Python 包元数据与版本约束
├── requirements.txt           # 依赖清单（torch>=2.4.0 等）
├── mod/
│   ├── STS1AILiveAssistant.jar# 游戏内助手 Mod（可直接放入 mods/）
│   ├── ModTheSpire.json
│   ├── src/                   # Mod Java 源码
│   └── 说明.txt                # Mod 使用说明
├── scripts/
│   └── export_ema.py          # 从训练权重剥离生成纯 EMA 推理权重
└── sts1ai/
    ├── model.py               # Tokenized Transformer 模型定义
    ├── evaluate.py            # 固定种子批量确定性评估
    ├── train.py               # 强化学习主训练框架
    ├── episode_groups.py      # 整局 CRN-RLOO 轨迹装配
    ├── sil.py                 # 致死战斗定向正样本 SIL
    ├── workers.py             # 多进程异步环境池
    ├── matchkeep.py           # Match & Keep 事件推理辅助
    ├── optim.py               # Muon + Adam 混合优化器
    └── live/                  # 实机游戏联动脚本（play.py / relay.py / record.py）
```

---

## 致谢

- 感谢 [sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed) 提供的高性能 C++《杀戮尖塔》模拟器内核；
- 感谢 **ModTheSpire**、**BaseMod** 与 **CommunicationMod** 社区为《杀戮尖塔》AI 联动提供的基础设施。

---

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源，欢迎自由使用、修改与二次分发（含游戏内 Mod）。
