# 接入真游戏：思路（2026-12-06，草稿，给自己看）

## 更新（2026-12-06 晚）：改用 latios 现成的桥接
- latioswang/sts（MIT）的 `research/realgame/` 已有完整 C++ 桥接（本地 sparse clone 在 `ext/latios_sts/`）：CommClient（经 commrelay.py 的 Unix socket）、ActionSender（模拟器动作 → CommunicationMod 命令，含事件/商店/奖励/选牌/地图/Match and Keep/确认键时序）、Compare（逐字段比对）、StateConverter（**从游戏 JSON 重建 GameContext/BattleContext**）、Mirror（同种子镜像）、Live（每个决策都从 JSON 重建模拟器状态 → 模拟器分叉不会带偏）。只在 Apple 芯片 Mac 上跑过，Windows 要换 Unix socket 和 bash 脚本
- 计划：把 realgame 的 CommClient/ActionSender/Compare/StateConverter/CommJson/GameIds 编进我们的 sts_env；仿 Live.cpp 写 LiveRL：决策时用 StateConverter 得到 gc/bc → 灌进 RLEnv（新接口：载入外部状态并枚举合法动作）→ Python 回调我们的网络 → 动作 idx 的 bits 交给 ActionSender 发命令。CommClient 换成 Python 回调实现（我们的进程由 CommunicationMod 直接启动，stdin/stdout）
- 实测（种子 5G0TF4I6MMKHC，-3614108648844509）：模拟器 env.reset(种子 & 2^64-1) 的第一场怪、开局手牌、抽牌堆顺序都对上（游戏 draw_pile 列表末尾是堆顶）；卡牌奖励没对上 → 存档没全解锁（卡池开局即定）。已改存档全解锁 + 四角色 A20（备份 `tmp\sts_prefs_backup_20261206_235504\`）
- 涅奥：上一局没打到一幕 Boss 时只有 2 个小选项（模拟器按 4 个）；StateConverter 有 `neowOptionFromText`


## 0. 目标与边界
- 在 Steam 正版杀戮尖塔1里让模型自己打（铁甲为主），用创意工坊的标准 mod 链：ModTheSpire + BaseMod + CommunicationMod（都在创意工坊，订阅后用"带 mod 启动"）。
- **不读随机数**规则不变：策略只吃我们自己的 obs（已过 leak_test），模拟器里有真种子也不给网络。
- 待确认：用户说的"支持创意工坊的 api"= 用创意工坊上的 CommunicationMod 作接口（我的理解，先按这个做）；还是以后要把我们自己的 mod 发到创意工坊（那要写 Java mod，见第 7 节）。

## 1. CommunicationMod 协议要点（README，未实测的打 ?）
- 游戏启动外部进程：配置文件里 `command=...`（SpireConfig，位置大概是 `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`?，要手动改，**在 C 盘，需用户同意或用户自己改**）。写成 `command=D\:\\Projects\\sts1-ai\\.venv\\Scripts\\python.exe -m sts1ai.live.bridge`（工作目录未知 → 在脚本里 chdir 到项目根，PYTHONPATH 写死）。
- 握手：进程启动后 stdout 打 `ready\n`（小写，spirecomm 这么做），约 10 秒内不发就被杀。stdout 只发命令，日志一律写文件（stdout 会被当命令/进游戏日志）。
- 游戏每到稳定状态发一行 JSON：`available_commands`、`ready_for_command`、`in_game`、`game_state`；出错发 `{"error":..., "ready_for_command":true}`（README 写的是 Python 的 True，解析要宽松）。
- 命令：`START IRONCLAD [asc] [seed字符串]`、`PLAY 手牌序号(从1开始) [目标=怪物数组下标从0开始]`、`END`、`POTION use|discard 槽位? [目标]`、`CHOOSE 序号|名字`、`PROCEED`(=CONFIRM)、`RETURN`(=SKIP/CANCEL/LEAVE)、`STATE`、`WAIT n`、`KEY`、`CLICK`。CHOOSE 序号起点?、药水槽位起点? 要实测。
- 状态里有：seed（有符号 long）、floor/act/asc/hp/gold/deck/relics(counter)/potions/map(symbol, x, y, children)/screen_type/screen_state/choice_list?/combat_state(hand/draw/discard/exhaust/limbo, 卡有 id/uuid/upgrades/cost/is_playable/has_target，monsters 有 id/hp/block/intent/move_id/move_adjusted_damage/move_hits/powers，player 有 energy/block/powers)。
- 已知坑：Match and Keep 状态不全；满药水栏拿药无反馈；手牌选择不能取消选中；没开快速模式没测过；**卡名是本地化的，一律用 id 不用 name**；draw_pile 可能是真实顺序（网络反正不看它，我们用模拟器的已排序 obs）。

## 2. 总体方案：模拟器镜像（推荐）
网络的 obs 大量依赖模拟器副本（下一招概率、回合结束预览、每个动作的 action_effects、路线摘要…），从 JSON 重写一遍不现实。所以：
1. 开局用 START 指定种子，或读 `game_state.seed`；`env.reset(seed_as_uint64, asc)` 在模拟器里开同一局（sts_lightspeed 本来就用游戏的 long 种子；字母种子 ↔ long 的换算按游戏 SeedHelper 写一个函数）。
2. 每个决策：在模拟器上算 obs/mask → 网络（EMA 权重、CPU 就够，贪心）选动作 idx → 翻成 CommunicationMod 命令发出 → 等游戏新状态 → 模拟器 `env.step(idx)` → **逐项比对**游戏 JSON 和模拟器状态。
3. latios 分支用真游戏 1765 局逐步比对过（铁甲 422 局零差异），所以大多数时候两边自然一致。已知不可复现的随机：发现（Discovery）按帧率的随机、信使补货卡、回合末消耗的洗牌顺序、秘密传送门计时器 → 这些点必然分叉，要能**按游戏状态改写模拟器**。

### 2.1 比对（每步）
- 战斗外：floor、act、hp/maxhp、gold、牌组（id+升级的多重集）、遗物（id+counter）、药水、screen 类型、选项列表（奖励卡、商店货架、事件选项、地图下一步）。
- 战斗内：手牌（按 id+升级+费用，顺序）、抽/弃/消耗堆多重集、能量、格挡、玩家 powers、每个怪 id/hp/block/powers/intent/伤害×段数（move_id 需要和模拟器的 MonsterMoveId 对一张表）。
- 不一致：写日志（两边 diff + 最近 N 步），进入"修正"或"暂停交人"。

### 2.2 修正（要在 C++ 绑定里加的接口）
- 最省事的通用办法：`Env.patch(dict)`，只支持我们确实会遇到的字段：手牌/抽牌堆/弃牌堆/消耗堆内容（按游戏给的列表重建 CardInstance，抽牌堆顺序反正不进 obs，但要让后续模拟合理 → 按游戏真实顺序放，模拟器后续抽牌就能对上）、商店某格的卡/价格、奖励卡列表、怪物 hp/block/powers/下一招、玩家 hp/gold/powers。
- 修正后继续镜像。分叉太大（比如事件结果、地图）就停下让人手动打这一步，然后从游戏状态"整体重建"：这需要 `Env.from_game_json(...)`（大工程，先不做，先看实际分叉频率）。
- 风险：模拟器内部还有不进 JSON 的状态（各种 RNG 计数器、怪物内部计数）。修正只改可见部分，RNG 用模拟器自己的，**正好符合不读随机数**（网络本来就不看）。

## 3. 动作 ↔ 命令映射（按 ACTION_LAYOUT，NUM_ACTIONS 234）
- 出牌 (h, t)：`PLAY h+1 t`；模拟器手牌顺序要和游戏一致（比对时校验），目标下标 = 怪物数组下标（模拟器怪物槽位顺序和游戏 monsters 数组是否一致要验证，死掉的怪 is_gone 也占位）。
- 药水 (slot, t)：`POTION use slot t`（槽位起点实测）。丢药水我们屏蔽了，不用。
- 结束回合：`END`。
- 选牌（手牌选择/网格选择 96 格）：模拟器的选项编号 → 找到对应卡（id+升级，抽牌堆来源的选项是按 id 排序编号的）→ 在游戏 choice_list / 网格里找同一张卡（同 id+升级的多张随便挑一张，等价）→ `CHOOSE i`，多选完 `PROCEED`。
- 通用选项（事件、营火、Neow、Boss 宝箱、地图）：营火编号 = 选项类型（0 休息 1 升级…），映射到游戏 choice_list 的名字（"rest"/"smith"/…）；地图选下一格按 x 坐标对；事件选项按顺序对（要逐个事件核对模拟器选项顺序和游戏是否一致，latios 都验证过顺序，应该基本对）。
- 奖励界面：模拟器的"拿第 k 个奖励/选卡/跳过"→ 游戏里 CHOOSE 对应奖励项 → 卡奖励界面 CHOOSE 卡名(用序号) / `RETURN` 跳过（或 Singing Bowl）。金币/药水/遗物奖励顺序按游戏 rewards 列表对。
- 商店：买卡/遗物/药水/删牌 → CHOOSE 对应货架项（按 id 找），删牌再进网格选牌；离开 `RETURN`/`PROCEED`。
- 游戏有、模拟器没有的"点一下"界面（进商店房间要先 CHOOSE shop、宝箱要先开、战斗奖励后 PROCEED、Boss 后的过场、Neow 对话页等）：桥接层自动处理，不问网络。做一张 screen_type → 处理函数 表。

## 4. 代码结构
- `sts1ai/live/protocol.py`：stdin 读线程 + 队列、发命令、超时、错误处理（照 spirecomm 的 coordinator 写，不依赖它）。
- `sts1ai/live/mirror.py`：模拟器镜像、比对、修正。
- `sts1ai/live/actions.py`：idx → 命令；游戏 screen → 自动处理。
- `sts1ai/live/bridge.py`：入口；载入 checkpoint（`build_model` + `load_net`，按存档角色）、循环打局；每局写 `runs/live/<时间>_<种子>.jsonl`（每步：游戏 JSON、模拟器摘要、动作、概率前 5、diff）。
- C++：`Env.state_summary()`（比对用的模拟器摘要，dict）、`Env.patch(...)`；monster move id 映射表；种子字符串换算（可 Python）。
- 本机：`scripts\live_bridge.bat` 打印要填进 config 的 command 行；不往 C 盘写（config 让用户自己改，或征得同意后改那一行）。

## 5. 分步验证
1. 只读模式：桥接只打 `ready`、收 JSON、写日志，人自己玩一局 → 看 JSON 字段（screen_type 全集、choice_list 位置、索引起点）。
2. 镜像只比对：人玩，桥接把人的操作反推成模拟器动作并比对（或同种子模拟器跟着走）→ 统计分叉点。这一步就能定下映射表。
3. AI 打一层（Neow + 第一战），每步比对，有 diff 就停。
4. AI 打整局，固定若干种子；和模拟器同种子贪心的结果对照（应该基本一样，除不可复现随机）。
5. 速度：游戏开快速模式；每步网络 CPU 推理几毫秒，瓶颈在游戏动画。

## 6. 风险/未知
- 游戏版本：创意工坊的 ModTheSpire 要求游戏版本对得上（StS 1 最终版 2.3.x），latios 比对用的版本不清楚，有差异就会频繁分叉。
- 中文界面：名字本地化，必须全用 id。
- CommunicationMod 是否暴露全部需要的信息（事件内部数值、Match and Keep 不全）→ 我们的数值来自模拟器镜像，不靠 JSON，影响小。
- 观者：姿态不在 JSON 里（latios 说只能间接比对），只能靠镜像；铁甲不受影响。

## 7. 备选：自己写 Java mod（以后要上创意工坊再考虑）
- 直接在游戏进程里 hook（BaseMod 订阅 PostBattle/OnStartTurn 等），用 socket 和 Python 通信，界面上画 AI 的推荐/概率（"看 AI 怎么想"）。比 CommunicationMod 灵活，但要 Java 开发 + 打包上传工坊。先用 CommunicationMod 跑通，再决定。
