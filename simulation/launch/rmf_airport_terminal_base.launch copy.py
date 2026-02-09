from launch import LaunchDescription
from launch.actions import (
    ExecuteProcess, RegisterEventHandler, LogInfo, TimerAction,
    OpaqueFunction, EmitEvent
)
from launch.event_handlers import (
    OnProcessStart, OnProcessExit
)
from launch.events import Shutdown as ShutdownEvent
from launch_ros.actions import Node
import os
import sys
import psutil
import rclpy
from std_msgs.msg import Bool
# 1.23 可以一键启动，但是不能自动重启
# 定义全局变量
RMF_WS_PATH = "/home/suda/rmf_ws_2"
DRONE_UGV_WS_PATH = "/home/suda/drone_ugv_ws"
ALGORITHM_TYPE = "rl_version_1"

# 全局变量：标记实验是否完成
experiment_completed = False

def kill_rmf_processes(context, *args, **kwargs):
    """杀死所有RMF/仿真相关进程（清理残留，包含RViz）"""
    LogInfo(msg="🧹 清理残留的RMF/ROS2进程...").execute(context)
    try:
        # 新增rviz2进程清理，确保彻底关闭所有相关进程
        target_processes = ['gzserver', 'gzclient', 'ros2', 'python3', 'gz', 'rviz2']
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            # 跳过当前launch进程和父进程
            if proc.info['pid'] in [os.getpid(), os.getppid()]:
                continue
            # 按进程名清理 + 按命令行过滤RMF相关进程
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

def check_experiment_complete(context, *args, **kwargs):
    """定时检查实验是否完成（兼容Humble）"""
    global experiment_completed
    if experiment_completed:
        return []
    
    try:
        rclpy.init(args=[])
        node = rclpy.create_node('experiment_checker')
        
        def complete_callback(msg):
            global experiment_completed
            if msg.data and not experiment_completed:
                experiment_completed = True
                LogInfo(msg="📡 接收到实验完成事件！").execute(context)
                restart_system(context)
        
        subscription = node.create_subscription(
            Bool,
            '/experiment_complete',
            complete_callback,
            10
        )
        
        timeout = 5.0
        start_time = node.get_clock().now()
        while (node.get_clock().now() - start_time).nanoseconds / 1e9 < timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            if experiment_completed:
                break
        
        node.destroy_node()
        rclpy.shutdown()
        
    except Exception as e:
        LogInfo(msg=f"⚠️  检查实验完成状态失败：{e}").execute(context)
    
    if not experiment_completed:
        TimerAction(period=2.0, actions=[OpaqueFunction(function=check_experiment_complete)]).execute(context)
    
    return []

def restart_system(context, *args, **kwargs):
    """任务完成后重启整个系统（彻底修复版本）"""
    global experiment_completed
    if not experiment_completed:
        return []
    
    LogInfo(msg="\n🎉 检测到任务100%完成！开始优雅重启实验系统...").execute(context)
    
    # 第一步：彻底清理所有进程（包含RViz）
    kill_rmf_processes(context)
    
    # 第二步：生成重启脚本（核心修复：绕过ExecuteProcess的参数限制）
    restart_script = f"""
    #!/bin/bash
    # 延迟10秒，确保所有进程彻底关闭
    sleep 10
    
    # 启动新的实验系统（新开终端）
    source /opt/ros/humble/setup.bash
    cd {DRONE_UGV_WS_PATH}
    source install/setup.bash
    gnome-terminal --title="RMF Auto Experiment" -- ros2 launch data_collect rmf_auto_experiment.launch.py
    
    # 输出日志
    echo "✅ RMF实验系统重启命令已执行"
    """
    
    # 保存重启脚本到临时文件
    script_path = "/tmp/rmf_restart.sh"
    with open(script_path, 'w') as f:
        f.write(restart_script)
    
    # 赋予执行权限
    os.chmod(script_path, 0o755)
    
    # 第三步：执行重启脚本（不使用detached参数，改用nohup后台执行）
    ExecuteProcess(
        cmd=[
            "/bin/bash",
            "-c",
            f"nohup {script_path} > /tmp/rmf_restart.log 2>&1 &"
        ],
        output="screen",
        emulate_tty=True,
        shell=True
    ).execute(context)
    
    LogInfo(msg="🔄 重启脚本已执行！10秒后新实验系统将在新终端启动...").execute(context)
    LogInfo(msg="📜 重启日志可查看：/tmp/rmf_restart.log").execute(context)
    
    # 第四步：延迟发布ShutdownEvent，确保重启脚本完全执行
    TimerAction(period=2.0, actions=[
        EmitEvent(event=ShutdownEvent(reason="Experiment completed, restarting..."))
    ]).execute(context)
    
    experiment_completed = False
    return []

def generate_launch_description():
    # --------------------------
    # 1. 清理残留进程
    # --------------------------
    clean_processes = OpaqueFunction(function=kill_rmf_processes)

    # --------------------------
    # 2. 启动航站楼场景（核心）
    # --------------------------
    launch_terminal_cmd = f"""
    /bin/bash -c '
    cd {RMF_WS_PATH} && 
    source /opt/ros/humble/setup.bash && 
    source install/setup.bash && 
    ros2 launch rmf_demos_gz_classic airport_terminal.launch.xml
    '
    """
    launch_terminal = ExecuteProcess(
        cmd=[launch_terminal_cmd],
        output="screen",
        emulate_tty=True,
        shell=True,
        name="launch_terminal",
        log_cmd=True
    )

    # --------------------------
    # 3. 加载红色立方体
    # --------------------------
    spawn_red_cube_cmd = f"""
    /bin/bash -c '
    cd {RMF_WS_PATH} && 
    source /opt/ros/humble/setup.bash && 
    source install/setup.bash && 
    ros2 launch simulation spawn_red_cube_in_rmf.launch.py
    '
    """
    spawn_red_cube = ExecuteProcess(
        cmd=[spawn_red_cube_cmd],
        output="screen",
        emulate_tty=True,
        shell=True,
        name="spawn_red_cube"
    )

    # --------------------------
    # 4. 启动任务监控节点
    # --------------------------
    task_monitor_cmd = f"""
    /bin/bash -c '
    cd {RMF_WS_PATH} && 
    source /opt/ros/humble/setup.bash && 
    source install/setup.bash && 
    ros2 run robot_dispose_adapter task_monitor_node
    '
    """
    task_monitor_node = ExecuteProcess(
        cmd=[task_monitor_cmd],
        output="screen",
        emulate_tty=True,
        shell=True,
        name="task_monitor_node"
    )

    # --------------------------
    # 5. 启动自定义任务节点
    # --------------------------
    custom_task_cmd = f"""
    /bin/bash -c '
    cd {RMF_WS_PATH} && 
    source /opt/ros/humble/setup.bash && 
    source install/setup.bash && 
    ros2 run rmf_custom_tasks_self single_point_task_publisher
    '
    """
    custom_task_publisher = ExecuteProcess(
        cmd=[custom_task_cmd],
        output="screen",
        emulate_tty=True,
        shell=True,
        name="custom_task_publisher"
    )

    # --------------------------
    # 6. 决策节点
    # --------------------------
    rl_dispatcher_cmd = f"""
    /bin/bash -c '
    cd {DRONE_UGV_WS_PATH} && 
    source /opt/ros/humble/setup.bash && 
    source install/setup.bash && 
    ros2 run rl_dispatcher rl_dispatcher_node_version_1 --ros-args -p mode:=infer
    '
    """
    rl_dispatcher_node = ExecuteProcess(
        cmd=[rl_dispatcher_cmd],
        output="screen",
        emulate_tty=True,
        shell=True,
        name="rl_dispatcher_node"
    )

    # --------------------------
    # 7. 无人机目标模拟节点
    # --------------------------
    auto_send_waypoints_cmd = f"""
    /bin/bash -c '
    cd {DRONE_UGV_WS_PATH} && 
    source /opt/ros/humble/setup.bash && 
    source install/setup.bash && 
    ros2 run image_processing auto_send_waypoints
    '
    """
    auto_send_waypoints = ExecuteProcess(
        cmd=[auto_send_waypoints_cmd],
        output="screen",
        emulate_tty=True,
        shell=True,
        name="auto_send_waypoints"
    )

    # --------------------------
    # 8. 数据收集节点
    # --------------------------
    data_recorder_node = Node(
        package="data_collect",
        executable="data_recorder_node",
        name="data_recorder_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {"use_sim_time": True},
            {"algorithm_type": ALGORITHM_TYPE}
        ],
        arguments=["--ros-args", "-p", f"algorithm_type:={ALGORITHM_TYPE}"]
    )

    # --------------------------
    # 9. 启动顺序（保留你的逻辑）
    # --------------------------
    start_sequence = [
        LogInfo(msg="="*80),
        LogInfo(msg=f"🚀 启动RMF自动实验系统({ALGORITHM_TYPE }算法）"),
        LogInfo(msg="="*80),
        clean_processes,
        
        # 启动航站楼场景（延迟2秒）
        TimerAction(period=2.0, actions=[
            LogInfo(msg="🏗️  启动航站楼场景..."),
            launch_terminal
        ]),
        
        # 延迟30秒加载立方体
        TimerAction(period=30.0, actions=[
            LogInfo(msg="📦 加载红色立方体模型..."),
            spawn_red_cube
        ]),
        
        # 延迟35秒启动任务监控
        TimerAction(period=35.0, actions=[
            LogInfo(msg="📋 启动任务监控节点..."),
            task_monitor_node
        ]),
        
        # 延迟40秒启动自定义任务发布
        TimerAction(period=40.0, actions=[
            LogInfo(msg="📤 启动自定义任务发布节点..."),
            custom_task_publisher
        ]),
        
        # 延迟45秒启动贪心调度节点
        TimerAction(period=45.0, actions=[
            LogInfo(msg="🧠 启动纯贪心调度节点..."),
            rl_dispatcher_node
        ]),
        
        # 延迟50秒启动无人机模拟节点
        TimerAction(period=50.0, actions=[
            LogInfo(msg="✈️  启动无人机目标模拟节点..."),
            auto_send_waypoints
        ]),
        
        # 延迟55秒启动数据收集节点
        TimerAction(period=55.0, actions=[
            LogInfo(msg="📊 启动实验数据收集节点..."),
            data_recorder_node,
            # 启动完成后检查实验状态
            TimerAction(period=5.0, actions=[
                OpaqueFunction(function=check_experiment_complete)
            ])
        ])
    ]

    # --------------------------
    # 10. 监听数据收集节点退出
    # --------------------------
    data_recorder_exit_listener = RegisterEventHandler(
        OnProcessExit(
            target_action=data_recorder_node,
            on_exit=[
                LogInfo(msg="⚠️  数据收集节点已退出，准备重启系统..."),
                OpaqueFunction(function=restart_system)
            ]
        )
    )

    # --------------------------
    # 11. 系统启动完成提示
    # --------------------------
    system_ready_log = RegisterEventHandler(
        OnProcessStart(
            target_action=data_recorder_node,
            on_start=[
                LogInfo(msg="\n" + "="*80),
                LogInfo(msg="✅ RMF自动实验系统启动完成！"),
                LogInfo(msg=f"✅ 算法类型：{ALGORITHM_TYPE}"),
                LogInfo(msg="✅ 系统将在任务100%完成后自动重启"),
                LogInfo(msg="="*80)
            ]
        )
    )

    # --------------------------
    # 组装LaunchDescription
    # --------------------------
    return LaunchDescription([
        *start_sequence,
        data_recorder_exit_listener,
        system_ready_log
    ])
