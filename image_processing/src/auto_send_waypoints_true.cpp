#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <chrono>
#include <vector>
#include <string>
#include <random>

using namespace std::chrono_literals;
using StringMsg = std_msgs::msg::String;

struct WaypointInfo
{
    std::string cube_name;
    std::string waypoint;
    std::string x;
    std::string y;
    std::string z;
    int priority;
    int ros_time_sec;
};

class AutoSendWaypointsNode : public rclcpp::Node
{
public:
    AutoSendWaypointsNode()
        : Node("auto_send_waypoints_node"),
          current_waypoint_idx_(0)
    {
        task_monitor_pub_ =
            this->create_publisher<StringMsg>("/task_monitor/start", 10);

        waypoints_ = {
            {"red_cube_west_koi_pond", "west_koi_pond", "34.32", "-10.13", "0.5", 0, 164},
            {"red_cube_n08", "n08", "59.61", "-7.42", "0.5", 0, 244},
            {"red_cube_junction_south_west", "junction_south_west", "84.56", "-38.81", "0.5", 0, 392},
            {"red_cube_n14", "n14", "80.84", "-28.52", "0.5", 0, 399},
            {"red_cube_n13", "n13", "84.44", "-4.94", "0.5", 0, 412},
            {"red_cube_s08", "s08", "96.61", "-50.50", "0.5", 0, 444},
            {"red_cube_s10", "s10", "122.10", "-46.68", "0.5", 0, 556},
            {"red_cube_n23", "n23", "182.80", "-42.30", "0.5", 0, 811},
        };

        RCLCPP_INFO(this->get_logger(), "自动任务通知节点启动");
        RCLCPP_INFO(this->get_logger(), "共 %ld 个任务",
                    waypoints_.size());

        start_timer_ = this->create_wall_timer(
            10s,
            [this]()
            {
                publish_current_and_schedule_next();
                start_timer_->cancel();  // 只触发一次
            });
    }

private:
    std::string generate_task_id(const std::string &cube_name)
    {
        static std::mt19937 gen{std::random_device{}()};
        static std::uniform_int_distribution<> dis(100000, 999999);
        return cube_name + "_" + std::to_string(dis(gen));
    }

    void publish_current_and_schedule_next()
    {
        const auto &info = waypoints_[current_waypoint_idx_];
        std::string task_id = generate_task_id(info.cube_name);

        StringMsg msg;
        msg.data = task_id + "," + info.waypoint;
        task_monitor_pub_->publish(msg);

        RCLCPP_INFO(
            this->get_logger(),
            "发布第 %ld 个任务：%s | waypoint=%s | ROS_Time=%d",
            current_waypoint_idx_ + 1,
            task_id.c_str(),
            info.waypoint.c_str(),
            info.ros_time_sec);

        // 如果是最后一个任务，直接结束
        if (current_waypoint_idx_ + 1 >= waypoints_.size())
        {
            RCLCPP_INFO(this->get_logger(), "所有任务通知已发布完成！");
            return;
        }

        // 计算真实时间差
        int t_now = waypoints_[current_waypoint_idx_].ros_time_sec;
        int t_next = waypoints_[current_waypoint_idx_ + 1].ros_time_sec;
        int delay_sec = t_next - t_now;

        if (timer_)
            timer_->cancel();

        timer_ = this->create_wall_timer(
            std::chrono::seconds(delay_sec),
            [this]()
            {
                current_waypoint_idx_++;
                publish_current_and_schedule_next();
            });
    }

private:
    rclcpp::TimerBase::SharedPtr start_timer_;   // 专门用于首条触发
    rclcpp::TimerBase::SharedPtr timer_;
    std::vector<WaypointInfo> waypoints_;
    size_t current_waypoint_idx_;
    rclcpp::Publisher<StringMsg>::SharedPtr task_monitor_pub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<AutoSendWaypointsNode>());
    rclcpp::shutdown();
    return 0;
}
