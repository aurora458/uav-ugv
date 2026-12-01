# 机场协同实验台

在浏览器中查看机场 L1 层的导航地图、车队实况、任务回放和调度实验结果。应用使用 Python 标准库提供本地网页，通过 ROS 2 的车队话题读取实时位置。它也可以在一台普通 Windows 电脑上离线播放随附的实测任务。

![机场地图上的五支车队和当前配送进度](data/preview.png)

## 在 Windows 打开回放

从仓库根目录运行以下命令，然后在浏览器打开 [本机实验台](http://127.0.0.1:8765/)。

```powershell
py -3 apps/mission_console/server.py
```

Python 3.8 及以上版本均可用于回放。地图支持缩放、拖动和复位，点击「聚焦任务轨迹」可以近看小车从起点到终点的实测位置。「实验对照」里的「八任务进度回放」可以选择一次机场配送试验，拖动时间轴或以 10 倍速播放，查看每个采样时刻已经发布和完成的任务数、三台配送车累计里程。每轮均提供原始 CSV 下载。

![八站配送的实测任务进度与模型记录](data/experiments-preview.png)

## 在 ROS 2 环境查看实时态势

在本项目交付的 VirtualBox 虚拟机中，可选择调度器、重新运行八站配送并查看任务回执。[机场环境与复跑命令](reproduction/airport.md)

收到新鲜车队位置时，首页直接显示实时态势。离线打开时，首页显示实测导航回放。可用 [实时入口](http://127.0.0.1:8765/?mode=live) 或 [回放入口](http://127.0.0.1:8765/?mode=replay) 直接选择。

先启动 RMF 机场仿真，在同一 ROS 域内运行以下命令。将当前目录切换到本应用目录。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=24   # 改为机场实例使用的域
python3 server.py --live
```

可添加 `--experiment-csv /path/to/current_run.csv`，读取原项目记录器最新的完整数据行，在实时视图显示完成数、仿真用时和累计里程。`--port` 可指定其他本机端口。实时模式使用 `rmf_fleet_msgs/msg/FleetState`，每台设备显示车队、坐标、状态和接收时间。连续 12 秒没有新消息的车队会从当前地图移出。

服务只监听 `127.0.0.1`。浏览器和仿真运行在两台机器上时，可使用 SSH 本地转发。例如在 Windows 执行 `ssh -L 8765:127.0.0.1:8765 -N 用户名@虚拟机地址`，再打开上面的本机地址。使用端口映射的虚拟机还需提供相应的 SSH 端口和登录选项。

## 数据来源与解读

- 底图来自 Open-RMF `rmf_demos` 2.0.3 的官方机场。墙线使用建筑坐标的量尺换算为米，导航边来自生成的 L1 各车队导航图。派生数据随附上游许可证。[地图源码](https://github.com/open-rmf/rmf_demos/tree/9c6eb30295c5716abbb0d30f0d8ddace348ee244/rmf_demos_maps/maps/airport_terminal) · [Apache License 2.0](data/RMF-LICENSE.txt)
- 回放记录了 Gazebo Classic 11.10.2 和 ROS 2 Humble 中的一次官方机场导航。任务 `direct_4850a52a-4fd4-47b3-bc53-6db6e5bde01f` 由 `tinyRobot_0` 从 `s03` 执行至 `junction_n05`。时间轴使用采样时钟，其末帧距目标约 0.120 米。车队随后确认命令 9 已到站。
- 历史对照指标来自原项目的结果表。「任务数方差」是原分析代码用三个机器人的最终任务数计算的指标。原脚本按文件枚举顺序取每组前五份有效数据。原作者的 PPO 权重和运行种子未随仓库公开。若页面带有新训练记录，所列步数和评估回合来自这次重训的快照，训练环境为仓库的 `MockRMFEnv`。[原项目实验表](https://github.com/Jintao-Zhu/uav-ugv/blob/96bd78e3e6d554f9d464e5c8031df826026c68eb/data_collect/analysis_results/experiment_results_table.md)
- 这次以种子 42 重训，另外用 1000–1009 十个种子做确定性评估。Windows CPU 单线程运行原训练方法及回调，完整 PPO 和无队列重排版本各训练了 1,001,472 步。默认机场使用无队列重排版的最终权重。完整基线的原入口需要最佳检查点，仓库附上此次训练回调选中的第 75,000 步权重。两份发布模型在离线复评中各完成 80/80 项任务。下载权重、重训或逐回合核对的命令见[模型复现说明](reproduction/README.md)。
- 默认机场入口实际选择 PPO 的无队列重排版本。新训练的最终权重在 Ubuntu 中由原推理节点加载，一轮完成 8/8 项，耗时 573.70 仿真秒，三车合计 411.19 米。此次用独立中继将原站点通知按每 20 个仿真秒释放，ODE 步长为 5 毫秒。先前采用原墙钟发布器、1 毫秒步长的贪心试验也完成了 8/8，其八项通知的发布跨度只有 20 仿真秒。实验页分别列出各轮的物理条件，并提供原始 CSV 下载。[PPO 原始记录](data/runs/ppo-no-sort.csv) · [原发布设置的贪心记录](data/runs/greedy-original.csv)
- 按同一组 5 毫秒步长和 20 仿真秒通知间隔冷启动，原贪心调度器完成了 8/8 项，耗时 738.60 仿真秒，三车合计 393.46 米，分别完成 5、2、1 项。每个策略各自独立运行，单轮数字可用来检查运行链路，论文中的跨轮均值另列于「历史调度评估」。[匹配设置的贪心记录](data/runs/greedy-matched.csv)

## 验证

```bash
cd apps/mission_console
python -m unittest
```

`build_dataset.py` 可用 PyYAML 从原始机场地图、导出的导航图、任务响应、到站日志和两段实测轨迹重新生成 `data/mission.json`。可重复指定 `--run 策略名 记录器CSV 物理步长毫秒`，归档该轮首次记录到 8/8 时的仿真用时、三车合计里程和原 CSV 的 SHA-256。任务发布跨度按记录器中首次非零到首次八项的两行计算，采样间隔为五个仿真秒。运行应用只需随附的数据包。非实时模式的 `/api/live` 会明确返回 `enabled=false`。
