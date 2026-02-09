#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
import csv
import os
from datetime import datetime
import math
from collections import defaultdict
# 1.23 新增：导入退出事件相关消息，这个节点会设置实验序号（之前为了开五个进程搞的）
from std_msgs.msg import String, Bool
from rclpy.executors import ShutdownException

# 导入消息类型
from rmf_fleet_msgs.msg import FleetState
from rosgraph_msgs.msg import Clock

class RMFExperimentDataRecorder(Node):
    def __init__(self):
        super().__init__('rmf_experiment_data_recorder')
        self.get_logger().info("🚀 初始化RMF实验数据收集节点（适配时间戳采集）...")
        
        # 1. 设置use_sim_time
        try:
            sim_time_param = rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)
            self.set_parameters([sim_time_param])
            self.get_logger().info(f"✅ use_sim_time已设置为：{self.get_parameter('use_sim_time').value}")
        except Exception as e:
            self.get_logger().warn(f"⚠️ 设置use_sim_time警告：{e}")
        
        # 2. 算法类型参数
        self.declare_parameter("algorithm_type", "tan_xin")
        self.algorithm_type = self.get_parameter("algorithm_type").value
        self.get_logger().info(f"🔧 当前算法类型：{self.algorithm_type}")
        
        # ====== 新增：实验序号参数 ======
        self.declare_parameter("experiment_id", 1)
        self.experiment_id = self.get_parameter("experiment_id").value
        self.get_logger().info(f"🔢 当前实验序号：{self.experiment_id}")

        # 3. CSV配置
        self.csv_dir = "/home/suda/drone_ugv_ws/src/data_collect/experiment_results"
        os.makedirs(self.csv_dir, exist_ok=True)
      
        # ====== 修改后 ======
        self.csv_filename = f"{self.csv_dir}/{self.algorithm_type}_experiment_{self.experiment_id}_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self.csv_header = [
            "time", "algorithm_type", "total_experiment_time",
            "total_tasks", "completed_tasks", "completion_rate",
            "avg_wait_time", "max_wait_time", "min_wait_time",
            "avg_completion_time", "total_movement_distance",
            "robot_0_task_count", "robot_1_task_count", "robot_2_task_count",
            "robot_0_distance", "robot_1_distance", "robot_2_distance",
            "robot_0_idle_ratio", "robot_1_idle_ratio", "robot_2_idle_ratio",
            "active_tasks"
        ]
        self._init_csv()
        
        # 4. 航点坐标
        self.waypoint_coords = {
            "junction_n01": (1.57, -45.93),
            "n08": (59.61, -7.42),
            "n14": (80.84, -28.52),
            "n13": (84.44, -4.94),
            "n23": (182.80, -42.30),
            "west_koi_pond": (34.32, -10.13),
            "s08": (96.61, -50.50),
            "s10": (122.10, -46.68),
            "s11": (152.73, -43.00),
            "junction_south_west": (84.56, -38.81)
        }
        
        # 5. 核心数据缓存
        self.current_sim_time = 0.0
        self.experiment_start_time = self.current_sim_time
        self.task_data = {}
        self.robot_last_pos = {}
        self.robot_total_dist = defaultdict(float)
        self.robot_task_count = defaultdict(int)
        self.robot_busy_time = defaultdict(float)
        self.robot_last_status = defaultdict(bool)
        self.last_callback_time = 0.0
        # 新增：标记是否已完成100%（避免重复触发）
        self.is_experiment_complete = False
        # 新增：发布完成事件（供launch监听）
        self.completion_pub = self.create_publisher(Bool, '/experiment_complete', 10)
        
        # 6. QoS配置
        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1000
        )
        
        # 7. 订阅核心话题
        self.create_subscription(Clock, '/clock', self.clock_callback, self.qos_profile)
        self.create_subscription(FleetState, '/fleet_states', self.fleet_state_callback, self.qos_profile)
        self.create_subscription(String, '/task_monitor/start', self.task_publish_callback, self.qos_profile)
        self.create_subscription(String, '/custom_task_completion', self.task_complete_callback, self.qos_profile)
        
        # 8. 定时写入CSV（5秒一次）
        self.write_timer = self.create_timer(5.0, self.write_experiment_data)
        
        self.get_logger().info(f"✅ 实验{self.experiment_id} | 数采节点初始化完成！CSV文件：{self.csv_filename}")


    def _init_csv(self):
        """初始化CSV表头"""
        with open(self.csv_filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_header)
            writer.writeheader()

    def clock_callback(self, msg):
        """更新仿真时间"""
        self.current_sim_time = msg.clock.sec + msg.clock.nanosec / 1e9
        if self.experiment_start_time == 0.0:
            self.experiment_start_time = self.current_sim_time

    def task_publish_callback(self, msg):
        """接收任务发布消息"""
        data = msg.data.split(",")
        if len(data) < 2:
            self.get_logger().warn(f"⚠️ 无效的任务发布格式：{msg.data}")
            return
        
        task_id = data[0].strip()
        waypoint = data[1].strip()
        
        if not task_id.startswith("red_cube_"):
            return
        
        self.task_data[task_id] = {
            "publish_time": self.current_sim_time,
            "complete_time": 0.0,
            "waypoint": waypoint,
            "robot": "",
            "is_completed": False,
            "wait_time": 0.0,
            "completion_time": 0.0
        }
        self.get_logger().info(f"📥 实验{self.experiment_id} | 任务发布：{task_id} | 航点：{waypoint} | 发布时间：{self.current_sim_time:.2f}秒")

    def task_complete_callback(self, msg):
        """接收任务完成消息"""
        data = msg.data.split(",")
        if len(data) < 4:
            self.get_logger().warn(f"⚠️ 无效的任务完成格式：{msg.data}")
            return
        
        task_id = data[0].strip()
        robot_name = data[1].strip()
        waypoint = data[2].strip()
        complete_time_sec = self.current_sim_time
        
        if task_id in self.task_data:
            # 关键修复：只计数一次
            if not self.task_data[task_id]["is_completed"]:
                self.task_data[task_id]["complete_time"] = complete_time_sec
                self.task_data[task_id]["robot"] = robot_name
                self.task_data[task_id]["is_completed"] = True
                self.task_data[task_id]["wait_time"] = complete_time_sec - self.task_data[task_id]["publish_time"]
                self.robot_task_count[robot_name] += 1
                self.get_logger().info(f"✅ 实验{self.experiment_id} | 任务完成：{task_id} | 执行机器人：{robot_name} | 等待时间：{self.task_data[task_id]['wait_time']:.2f}秒")
            else:
                self.get_logger().warn(f"⚠️ 任务 {task_id} 已完成，跳过重复计数")
        else:
            self.get_logger().warn(f"⚠️ 任务 {task_id} 未找到发布记录，跳过计数")


    def fleet_state_callback(self, msg):
        """更新机器人状态"""
        if msg.name != "deliveryRobot":
            return
        
        if self.last_callback_time == 0.0:
            self.last_callback_time = self.current_sim_time
        time_delta = self.current_sim_time - self.last_callback_time
        self.last_callback_time = self.current_sim_time
        
        for robot in msg.robots:
            robot_name = robot.name
            current_pos = (robot.location.x, robot.location.y)
            
            if robot_name in self.robot_last_pos:
                last_x, last_y = self.robot_last_pos[robot_name]
                delta_dist = math.hypot(current_pos[0]-last_x, current_pos[1]-last_y)
                self.robot_total_dist[robot_name] += delta_dist
            self.robot_last_pos[robot_name] = current_pos
            
            current_busy = (robot.task_id != "")
            if current_busy:
                self.robot_busy_time[robot_name] += time_delta
            self.robot_last_status[robot_name] = current_busy

    def write_experiment_data(self):
        """写入数据 + 检查完成率 + 完整日志输出"""
        # 基础统计
        total_tasks = len(self.task_data)
        completed_tasks = sum(1 for t in self.task_data.values() if t["is_completed"])
        total_experiment_time = self.current_sim_time - self.experiment_start_time
        completion_rate = (completed_tasks / total_tasks) * 100 if total_tasks > 0 else 0.0
        
        # 等待时间统计
        wait_times = [t["wait_time"] for t in self.task_data.values() if t["is_completed"] and t["wait_time"] > 0]
        avg_wait_time = sum(wait_times) / len(wait_times) if wait_times else 0.0
        max_wait_time = max(wait_times) if wait_times else 0.0
        min_wait_time = min(wait_times) if wait_times else 0.0
        
        # 平均完成时间
        avg_completion_time = avg_wait_time
        
        # 总移动距离
        total_movement_dist = sum(self.robot_total_dist.values())
        
        # 机器人空闲占比
        robot_idle_ratio = {}
        for robot in ["deliveryRobot_0", "deliveryRobot_1", "deliveryRobot_2"]:
            if total_experiment_time <= 0:
                robot_idle_ratio[robot] = 0.0
            else:
                busy_time = self.robot_busy_time.get(robot, 0.0)
                robot_idle_ratio[robot] = (total_experiment_time - busy_time) / total_experiment_time
        
        # 组装数据
        data = {
            "time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "algorithm_type": self.algorithm_type,
            "total_experiment_time": round(total_experiment_time, 2),
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "completion_rate": round(completion_rate, 2),
            "avg_wait_time": round(avg_wait_time, 2),
            "max_wait_time": round(max_wait_time, 2),
            "min_wait_time": round(min_wait_time, 2),
            "avg_completion_time": round(avg_completion_time, 2),
            "total_movement_distance": round(total_movement_dist, 2),
            "robot_0_task_count": self.robot_task_count.get("deliveryRobot_0", 0),
            "robot_1_task_count": self.robot_task_count.get("deliveryRobot_1", 0),
            "robot_2_task_count": self.robot_task_count.get("deliveryRobot_2", 0),
            "robot_0_distance": round(self.robot_total_dist.get("deliveryRobot_0", 0), 2),
            "robot_1_distance": round(self.robot_total_dist.get("deliveryRobot_1", 0), 2),
            "robot_2_distance": round(self.robot_total_dist.get("deliveryRobot_2", 0), 2),
            "robot_0_idle_ratio": round(robot_idle_ratio.get("deliveryRobot_0", 0.0) * 100, 2),
            "robot_1_idle_ratio": round(robot_idle_ratio.get("deliveryRobot_1", 0.0) * 100, 2),
            "robot_2_idle_ratio": round(robot_idle_ratio.get("deliveryRobot_2", 0.0) * 100, 2),
            "active_tasks": total_tasks - completed_tasks
        }
        
        # 写入CSV（即使完成100%也先写入最后一条数据）
        with open(self.csv_filename, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_header)
            writer.writerow(data)
        
        # ===================== 恢复完整日志输出 =====================
        self.get_logger().info(f"\n📊 实验{self.experiment_id} | 数据快照（{self.algorithm_type}）：")
        self.get_logger().info(f"   实验总耗时：{total_experiment_time:.2f}秒 | 总任务数：{total_tasks} | 完成数：{completed_tasks} | 完成率：{completion_rate:.2f}%")
        self.get_logger().info(f"   等待时间：均值{avg_wait_time:.2f}秒 | 最大值{max_wait_time:.2f}秒 | 最小值{min_wait_time:.2f}秒")
        self.get_logger().info(f"   平均完成时间：{avg_completion_time:.2f}秒 | 总移动距离：{total_movement_dist:.2f}米")
        # 恢复机器人详细数据打印
        self.get_logger().info(f"   机器人任务数：0:{self.robot_task_count.get('deliveryRobot_0',0)} 1:{self.robot_task_count.get('deliveryRobot_1',0)} 2:{self.robot_task_count.get('deliveryRobot_2',0)}")
        self.get_logger().info(f"   机器人移动距离：0:{self.robot_total_dist.get('deliveryRobot_0',0):.2f} 1:{self.robot_total_dist.get('deliveryRobot_1',0):.2f} 2:{self.robot_total_dist.get('deliveryRobot_2',0):.2f}米")
        self.get_logger().info(f"   机器人空闲占比：0:{robot_idle_ratio.get('deliveryRobot_0',0.0)*100:.2f}% 1:{robot_idle_ratio.get('deliveryRobot_1',0.0)*100:.2f}% 2:{robot_idle_ratio.get('deliveryRobot_2',0.0)*100:.2f}%")
        
        # ===================== 优化完成逻辑 =====================
        # 检查完成率是否100%且有任务（写入最后一条数据后再触发）
        if total_tasks > 0 and completion_rate == 100.0 and not self.is_experiment_complete:
            self.is_experiment_complete = True
            self.get_logger().info(f"\n🎉 实验{self.experiment_id} | 所有任务已100%完成！停止数据记录...")
            
            # 发布完成事件
            complete_msg = Bool()
            complete_msg.data = True
            self.completion_pub.publish(complete_msg)
            
            # 保存最后一条数据后，延迟关闭定时器（确保数据写入完成）
            self.create_timer(3.0, self.stop_recording)

    def stop_recording(self):
        """停止记录（不立即退出，确保数据写入）"""
        # 停止定时器（不再写入新数据）
        self.write_timer.cancel()
        self.get_logger().info(f"💾 实验{self.experiment_id} | 最终数据已保存至：{self.csv_filename}")
        self.get_logger().info(f"📈 实验最终统计：")
        self.get_logger().info(f"   总任务数：{len(self.task_data)} | 完成率：100%")
        self.get_logger().info(f"   机器人0：任务数{self.robot_task_count.get('deliveryRobot_0',0)} | 移动距离{self.robot_total_dist.get('deliveryRobot_0',0):.2f}米 | 空闲占比{self.robot_busy_time.get('deliveryRobot_0',0.0)/self.current_sim_time*100:.2f}%")
        self.get_logger().info(f"   机器人1：任务数{self.robot_task_count.get('deliveryRobot_1',0)} | 移动距离{self.robot_total_dist.get('deliveryRobot_1',0):.2f}米 | 空闲占比{self.robot_busy_time.get('deliveryRobot_1',0.0)/self.current_sim_time*100:.2f}%")
        self.get_logger().info(f"   机器人2：任务数{self.robot_task_count.get('deliveryRobot_2',0)} | 移动距离{self.robot_total_dist.get('deliveryRobot_2',0):.2f}米 | 空闲占比{self.robot_busy_time.get('deliveryRobot_2',0.0)/self.current_sim_time*100:.2f}%")
        self.get_logger().info("🛑 数据收集节点已停止记录，等待系统重启...")

    def shutdown_node(self):
        """安全关闭节点（仅在外部触发时调用）"""
        self.get_logger().info("🛑 数据收集节点正常退出")
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = RMFExperimentDataRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # 手动终止时，保存最后数据
        node.write_experiment_data()
        node.get_logger().info("🛑 数采节点终止，已保存最后数据")
    except ShutdownException:
        node.get_logger().info("🛑 数采节点正常退出（系统重启）")
    finally:
        # 不主动调用shutdown，由launch控制
        node.destroy_node()

if __name__ == '__main__':
    main()
