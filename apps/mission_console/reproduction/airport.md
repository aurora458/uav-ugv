# 在虚拟机中复跑机场配送

**如果只想看已记录的实验**，从仓库根目录运行 `python apps/mission_console/server.py`，即可用浏览器回放随附数据。回放只需 Python 标准库。要重新生成车队轨迹和任务 CSV，则使用下文的 VirtualBox 来宾系统入口。[实验台说明](../README.md)

## 来宾系统运行了什么

实测环境为 Ubuntu 22.04.5、ROS 2 Humble、Gazebo Classic 11.10.2 和 Open-RMF `rmf_demos` 2.0.3。机场由官方 `rmf_demos_gz_classic/airport_terminal.launch.xml` 无图形启动，使用官方机场地图、Gazebo 插件和配送车队适配器。来宾系统已准备好独立的 RMF 依赖、地图、模型资源及编译后的项目节点。[官方机场源码](https://github.com/open-rmf/rmf_demos/tree/9c6eb30295c5716abbb0d30f0d8ddace348ee244)

项目原机场入口 `simulation/launch/rmf_airport_terminal_base.launch.py` 选择无队列重排 PPO。它包含作者机器的绝对路径和全局进程清理逻辑。交付的来宾系统使用专属试验脚本逐项启动同一链路中的组件，为每轮创建独立输出目录。[原机场入口](../../../simulation/launch/rmf_airport_terminal_base.launch.py)

1. **通知与分配。** 原 `image_processing/auto_send_waypoints` 按固定顺序生成八条站点通知，模拟无人机上报。调度端分别使用 `rl_dispatcher_node_version_1`（无队列重排 PPO）、`rl_dispatcher_node`（完整 PPO）、`tan_xin`（贪心）或 `round_robin`（轮询）。两种 PPO 使用本次重训并校验哈希的检查点。[模型来源与选择](README.md)
2. **导航与到站。** 原单点服务 `/submit_single_nav_task` 将调度决定转换为 RMF 导航请求。RMF 车队适配器接单，三台 DeliveryRobot 在 Gazebo 航站楼中行驶。八站使用无碰撞的 1 米显示方块，替代作者未提供的 `RedCube` 资源。
3. **完成与记录。** 原监控节点遍历配送车队。在某个站点首次检测到 2 米内有车时，它记下一个符合条件的车号。该站连续 5 秒有车处于范围内，即触发 Gazebo 实体移除，并用先前记下的车号发出完成回执。中途有其他车辆接替也可满足距离条件。CSV 中的各车任务数按这些回执累加，实际派单车号另见调度器和 RMF 日志。本次来宾副本调整了记录器的输出目录。[原任务监控器](../../../robot_dispose_adapter/src/task_monitor.cpp) · [原实验记录器](../../../data_collect/data_collect/data_recorder_node.py)

## 为什么统一两处时间设置

在这台虚拟机上，15 毫秒 ODE 步长能让 TinyRobot 通过普通到站测试，但一次八站试验中三台配送车的合计有效里程为零。改用 **5 毫秒 ODE 步长、200 Hz 目标更新率** 后，用 DeliveryRobot 单独校准，到站停稳位置与导航图目标相差约 0.016 米。后续各策略均从该物理设置和同一组三车初始站点冷启动。

原通知器按墙钟计时，主机负载会改变两次通知之间实际经过的仿真时间。复跑脚本先接收原始消息，再由独立中继按 ROS `/clock` 原文转发到 `/task_monitor/start`。首项收到即发，其余七项各间隔至少 **20 个仿真秒**。每轮保留原始收件和转发时间。这个节拍是本次对比的统一条件，作者历史实验的完整启动参数和随机种子仍缺失。

## 在已配置的来宾系统复跑

以下入口随交付的来宾系统配置。克隆仓库后可以直接运行应用，在安装训练依赖后还可以复评模型。在全新的 Ubuntu 上运行机场，还需要准备上述系统依赖、模型资源及来宾目录中的启动脚本。进入已配置的来宾终端，每次执行一个策略，待上一轮结束后再启动下一轮。

```bash
cd ~/airport-project-check
bash matched-tools/run-strategy.sh ppo
```

同一入口支持 `greedy`、`round-robin` 和 `full-ppo`。每轮会重启专属机场，检查初始位置、建立八个显示实体，然后打印本轮 `repeat-*/evidence/` 路径。查阅其中的 `verified-result.json`、任务 CSV、`handoffs.log`、`recorder-completions.log` 和 `official-tasks.log`，即可追溯每项任务。

**飞控验证另有场景。** 在独立空场景中，PX4 `v1.16.0-rc2` 软件在环与地面车同时运行，实测收到仿真时钟、飞控与小车里程计、激光、深度图及坐标变换。机场配送试验从固定站点通知开始，未验证无人机在航站楼中自主覆盖、现场识别并连续触发地面配送的全过程。作者的原始 PPO 权重、完整实验运行清单及本地 CoveragePlanner 确切版本也未随上游提交发布。
