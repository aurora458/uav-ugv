from launch import LaunchDescription
from launch.actions import (
    ExecuteProcess, LogInfo, TimerAction, OpaqueFunction
)
from launch_ros.actions import Node
import os
import psutil

# 定义全局路径和算法类型
RMF_WS_PATH = "/home/suda/rmf_ws_2"
DRONE_UGV_WS_PATH = "/home/suda/drone_ugv_ws"
ALGORITHM_TYPE = "rl_version_1"

def kill_rmf_processes(context, *args, **kwargs):
    """清理残留的RMF/仿真相关进程"""
    LogInfo(msg="🧹 清理残留的RMF/ROS2进程...").execute(context)
    try:
        target_processes = ['gzserver', 'gzclient', 'ros2', 'python3', 'gz', 'rviz2']
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            if proc.info['pid'] in [os.getpid(), os.getppid()]:
                continue
            if (proc.info['name'] in target_processes) or (
                'rmf' in ' '.join(proc.info['cmdline']) if proc.info['cmdline'] else False
            ):
                try:
                    proc.kill()
                    LogInfo(msg=f"🔪 杀死进程：{proc.info['name']} (PID: {proc.info['pid']})").execute(context)
                except Exception as e:
                    LogInfo(msg=f"⚠️  杀死进程{proc.info['name']}失败：{e}").execute(context)
    except Exception as e:
        LogInfo(msg=f"⚠️  清理进程警告：{e}").execute(context)
    return []

def generate_launch_description():
    # --------------------------
    # 修复核心：命令格式改为单字符串，且用绝对路径+错误处理
    # --------------------------
    # 1. 启动航站楼场景（核心修复）
    launch_terminal_cmd = f"""
    set -e;  # 遇到错误立即退出
    cd "{RMF_WS_PATH}" || exit 1;
    source /opt/ros/humble/setup.bash;
    source install/setup.bash || echo "⚠️ RMF_WS未编译，尝试跳过";
    ros2 launch rmf_demos_gz_classic airport_terminal.launch.xml;
    """
    launch_terminal = ExecuteProcess(
        cmd=["/bin/bash", "-c", launch_terminal_cmd],  # -c 后跟完整单字符串
        output="screen",
        emulate_tty=True,
        shell=False,  # 关键：关闭shell=True，避免二次解析
        name="launch_terminal",
        log_cmd=True
    )

    # 2. 加载红色立方体（同格式修复）
    spawn_red_cube_cmd = f"""
    set -e;
    cd "{RMF_WS_PATH}" || exit 1;
    source /opt/ros/humble/setup.bash;
    source install/setup.bash || echo "⚠️ RMF_WS未编译，尝试跳过";
    ros2 launch simulation spawn_red_cube_in_rmf.launch.py;
    """
    spawn_red_cube = ExecuteProcess(
        cmd=["/bin/bash", "-c", spawn_red_cube_cmd],
        output="screen",
        emulate_tty=True,
        shell=False,
        name="spawn_red_cube"
    )

    # 3. 启动任务监控节点（同格式修复）
    task_monitor_cmd = f"""
    set -e;
    cd "{RMF_WS_PATH}" || exit 1;
    source /opt/ros/humble/setup.bash;
    source install/setup.bash || echo "⚠️ RMF_WS未编译，尝试跳过";
    ros2 run robot_dispose_adapter task_monitor_node;
    """
    task_monitor_node = ExecuteProcess(
        cmd=["/bin/bash", "-c", task_monitor_cmd],
        output="screen",
        emulate_tty=True,
        shell=False,
        name="task_monitor_node"
    )

    # 4. 启动自定义任务节点（同格式修复）
    custom_task_cmd = f"""
    set -e;
    cd "{RMF_WS_PATH}" || exit 1;
    source /opt/ros/humble/setup.bash;
    source install/setup.bash || echo "⚠️ RMF_WS未编译，尝试跳过";
    ros2 run rmf_custom_tasks_self single_point_task_publisher;
    """
    custom_task_publisher = ExecuteProcess(
        cmd=["/bin/bash", "-c", custom_task_cmd],
        output="screen",
        emulate_tty=True,
        shell=False,
        name="custom_task_publisher"
    )

    # 5. 决策节点（同格式修复）
    rl_dispatcher_cmd = f"""
    set -e;
    cd "{DRONE_UGV_WS_PATH}" || exit 1;
    source /opt/ros/humble/setup.bash;
    source install/setup.bash || echo "⚠️ DRONE_UGV_WS未编译，尝试跳过";
    ros2 run rl_dispatcher rl_dispatcher_node_version_1 --ros-args -p mode:=infer;
    """
    rl_dispatcher_node = ExecuteProcess(
        cmd=["/bin/bash", "-c", rl_dispatcher_cmd],
        output="screen",
        emulate_tty=True,
        shell=False,
        name="rl_dispatcher_node"
    )

    # 6. 无人机目标模拟节点（同格式修复）
    auto_send_waypoints_cmd = f"""
    set -e;
    cd "{DRONE_UGV_WS_PATH}" || exit 1;
    source /opt/ros/humble/setup.bash;
    source install/setup.bash || echo "⚠️ DRONE_UGV_WS未编译，尝试跳过";
    ros2 run image_processing auto_send_waypoints;
    """
    auto_send_waypoints = ExecuteProcess(
        cmd=["/bin/bash", "-c", auto_send_waypoints_cmd],
        output="screen",
        emulate_tty=True,
        shell=False,
        name="auto_send_waypoints"
    )

    # 7. 数据收集节点（无修改，Node类型不受影响）
    data_recorder_node = Node(
        package="data_collect",
        executable="data_recorder_node",
        name="data_recorder_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {"use_sim_time": True},
            {"algorithm_type": ALGORITHM_TYPE}
        ]
    )

    # --------------------------
    # 启动顺序（保留基础逻辑）
    # --------------------------
    start_sequence = [
        LogInfo(msg="="*80),
        LogInfo(msg=f"🚀 启动RMF实验系统({ALGORITHM_TYPE}算法）"),
        LogInfo(msg="="*80),
        OpaqueFunction(function=kill_rmf_processes),  # 清理残留进程
        
        # 按顺序启动
        TimerAction(period=2.0, actions=[
            LogInfo(msg="🏗️  启动航站楼场景..."),
            launch_terminal
        ]),
        TimerAction(period=30.0, actions=[
            LogInfo(msg="📦 加载红色立方体模型..."),
            spawn_red_cube
        ]),
        TimerAction(period=35.0, actions=[
            LogInfo(msg="📋 启动任务监控节点..."),
            task_monitor_node
        ]),
        TimerAction(period=40.0, actions=[
            LogInfo(msg="📤 启动自定义任务发布节点..."),
            custom_task_publisher
        ]),
        TimerAction(period=45.0, actions=[
            LogInfo(msg="🧠 启动调度节点..."),
            rl_dispatcher_node
        ]),
        TimerAction(period=50.0, actions=[
            LogInfo(msg="✈️  启动无人机目标模拟节点..."),
            auto_send_waypoints
        ]),
        TimerAction(period=55.0, actions=[
            LogInfo(msg="📊 启动实验数据收集节点..."),
            data_recorder_node,
            LogInfo(msg="\n" + "="*80),
            LogInfo(msg="✅ RMF实验系统一键启动完成！"),
            LogInfo(msg=f"✅ 算法类型：{ALGORITHM_TYPE}"),
            LogInfo(msg="="*80)
        ])
    ]

    return LaunchDescription(start_sequence)
