# 机场配送车 PPO 权重与离线复评

这里提供两份在 Windows 11 上用 CPU 单线程重新训练的 PPO 权重。两次训练均使用种子 42，执行上游节点自己的模型初始化、训练、检查点及评估回调。训练源代码来自[上游提交 96bd78e](https://github.com/Jintao-Zhu/uav-ugv/tree/96bd78e3e6d554f9d464e5c8031df826026c68eb/rl_dispatcher/rl_dispatcher)。

| 评估参数 | 发布文件 | 选取依据 | ZIP 文件的 SHA-256 |
|---|---|---|---|
| `no-sort` | `ppo-no-sort.zip` | `rl_dispatcher_node_version_1.py` 完成 1,001,472 步后的最终权重 | `c240031b3ca6c52054ffb46146d1b9d92e703cdef5c0d268124346b57d229f4f` |
| `full` | `ppo-full-best.zip` | `rl_dispatcher_node.py` 的原版评估回调在整轮训练中选中的最佳检查点，保存于第 75,000 步 | `ab48d98ba4b2b290d0a75f79c3fe3422fcd1ec9ae811f2a967c6ce4292e23950` |

基线入口默认查找作者的 `dispatching_ppo_final_17_best.zip`。该文件未随上游提交发布。本目录的 `full` 来自此次独立重训。

## 安装与复评

在仓库根目录创建并激活独立 Python 环境。验证配置为 Python 3.12.4、PyTorch 2.5.1+cpu、Stable-Baselines3 2.4.1、Gymnasium 1.0.0、NumPy 1.26.4、TensorBoard 2.18.0。以下命令适用于 Windows PowerShell。

```powershell
python -m venv .venv-ppo
.\.venv-ppo\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip install stable-baselines3==2.4.1 gymnasium==1.0.0 numpy==1.26.4 tensorboard==2.18.0
python apps/mission_console/reproduction/evaluate.py no-sort
python apps/mission_console/reproduction/evaluate.py full
```

评估脚本先核对文件哈希和训练步数，再在原版 `MockRMFEnv` 中逐个设置种子 1000–1009，以确定性策略运行十回合。每回合使用相同的八个航点任务，随机种子改变任务顺序。这十个种子用于训练结束后的独立检验；训练期间选择最佳模型另用每 5000 步一次、每次五回合的随机策略评估。两份发布权重均完成 80/80 个任务，十回合均正常终止。

| 权重 | 平均回合奖励 | 平均回合步数 |
|---|---:|---:|
| `no-sort` 最终模型 | 145.42 | 206.0 |
| `full` 回调最佳模型 | 813.87 | 537.9 |

这里的步数是离线环境步数。奖励与耗时是两个不同指标。本表比较的两个检查点使用不同选取规则；论文消融结论还需要单独的可比实验。逐回合期望值见 [models.json](models.json)。

## 重新训练

在同一环境的仓库根目录运行。每条命令使用一个尚未创建的输出目录。原节点保留 100 万步预算、2048 步采样轮次、每 1 万步存档和早停回调。本次两轮训练均跑完 489 个采样轮次。

```powershell
python apps/mission_console/reproduction/train.py no-sort --source . --output ../ppo-runs/no-sort-seed42
python apps/mission_console/reproduction/train.py full --source . --output ../ppo-runs/full-seed42
```

`no-sort` 的发布权重取自新输出目录的 `rl_models/dispatching_ppo_final_no_sort.zip`。要复现 `full` 的选择方式，使用 `rl_models/best/best_model.zip`。同一输出目录的 `rl_models/dispatching_ppo_final.zip` 与 `evaluation.json` 对应最终模型。训练日志和 TensorBoard 记录保留在各自的运行目录内或当前终端。上表哈希用于核对发布的 ZIP 文件；另一次训练生成的归档还会包含本轮保存信息。

## 与 ROS 仿真的关系

复评与重训只需要 Git 检出和 Python 环境。训练脚本从可信本地源码提取上游 `RLDispatcherNode._init_rl_model` 与 `start_training`，使用原版 `MockRMFEnv`、PPO 和回调；离线宿主提供控制台日志和退出处理。ROS 节点、Gazebo 世界、车队反馈和机器人实际到站属于独立的在线验证。

基线及 v1、v2、v3 的训练入口均导入 `mock_env.MockRMFEnv`。v2 的位置锚点修改及 v3 的弱奖励配置位于各自的在线环境。基线与 v1 在本次两轮训练中得到相同的最终策略参数。离线结果可用于核对训练和存档流程，无法据此估计这些在线消融对机场运行的效果。
