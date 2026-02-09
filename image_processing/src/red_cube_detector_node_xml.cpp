#include "rclcpp/rclcpp.hpp"
#include "opencv4/opencv2/opencv.hpp"
#include "cv_bridge/cv_bridge.h"
#include "onnxruntime_cxx_api.h"
#include "ament_index_cpp/get_package_prefix.hpp"
#include "image_processing/msg/red_cube_detection.hpp"

#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Vector3.h"

#include <filesystem>
#include <string>
#include <vector>
#include <memory>
#include <unordered_set>
#include <fstream>
#include <mutex>
#include <Eigen/Dense>
#include <algorithm>
#include <iomanip>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

class RedCubeDetectorNode : public rclcpp::Node
{
public:
    struct Waypoint {
        std::string name;
        float x, y, z;
        Waypoint(const std::string& n, float x_v, float y_v, float z_v) : name(n), x(x_v), y(y_v), z(z_v) {}
    };

    struct Detection {
        cv::Rect box;
        float confidence;
        int class_id;
        std::string class_name;
    };

    struct PoseData {
        std::string timestamp;
        float pos_x = 0, pos_y = 0, pos_z = 0;
        float ori_x = 0, ori_y = 0, ori_z = 0, ori_w = 1.0;
        int target_x = 0, target_y = 0;
        int64_t ros_sec = 0, ros_nsec = 0;
        std::string cloud_path;
    };

    RedCubeDetectorNode() : Node("red_cube_detector_node")
    {
        RCLCPP_INFO(this->get_logger(), "初始化红色立方体点云检测器...");

        try {
            initialize_ground_truth_waypoints();
            initialize_parameters();
            initialize_paths();
            initialize_onnx_runtime();
            
            detection_pub_ = this->create_publisher<image_processing::msg::RedCubeDetection>("/red_cube/detections", 10);
            check_timer_ = this->create_wall_timer(2000ms, std::bind(&RedCubeDetectorNode::check_new_files, this));

            // 加载已处理列表
            load_processed_files();
            
            RCLCPP_INFO(this->get_logger(), "节点启动成功，采用点云解算方案。");
        } catch (const std::exception &e) {
            RCLCPP_ERROR(this->get_logger(), "初始化失败: %s", e.what());
        }
    }

private:
    // --- 参数与路径 ---
    float fx_, fy_, cx_, cy_, conf_threshold_, nms_threshold_;
    int target_class_id_;
    std::string model_path_, image_save_path_, world_frame_ = "map";
    std::vector<Waypoint> ground_truth_waypoints_;
    std::unordered_set<std::string> processed_files_;
    std::mutex processed_mutex_;

    // --- ONNX ---
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    Ort::AllocatorWithDefaultOptions allocator_;
    const char *input_name_;
    std::vector<const char *> output_names_;
    std::vector<int64_t> input_dims_;
    int input_w_, input_h_;

    // --- ROS ---
    rclcpp::TimerBase::SharedPtr check_timer_;
    rclcpp::Publisher<image_processing::msg::RedCubeDetection>::SharedPtr detection_pub_;

    void initialize_ground_truth_waypoints() {
        ground_truth_waypoints_ = {
            {"red_cube_west_koi_pond", 34.32, -10.13, 0.5},
            {"red_cube_n14", 80.84, -28.52, 0.5},
            {"red_cube_n13", 84.44, -4.94, 0.5},
            {"red_cube_junction_south_west", 84.56, -38.81, 0.5},
            {"red_cube_s08", 96.61, -50.50, 0.5},
            {"red_cube_s10", 122.10, -46.68, 0.5},
            {"red_cube_n08", 59.61, -7.42, 0.5},
            {"red_cube_n23", 182.80, -42.30, 0.5}
        };
    }

    void initialize_parameters() {
        this->declare_parameter("camera_fx", 454.69f);
        this->declare_parameter("camera_fy", 454.69f);
        this->declare_parameter("camera_cx", 424.50f);
        this->declare_parameter("camera_cy", 240.50f);
        this->declare_parameter("confidence_threshold", 0.5f);
        this->declare_parameter("target_class_id", 0);

        this->get_parameter("camera_fx", fx_);
        this->get_parameter("camera_fy", fy_);
        this->get_parameter("camera_cx", cx_);
        this->get_parameter("camera_cy", cy_);
        this->get_parameter("confidence_threshold", conf_threshold_);
        this->get_parameter("target_class_id", target_class_id_);
        nms_threshold_ = 0.45f;
    }

    void initialize_paths() {
        // 自动定位路径逻辑
        std::string prefix = ament_index_cpp::get_package_prefix("image_processing");
        std::string base = prefix.substr(0, prefix.find("/install/")) + "/src/image_processing/";
        model_path_ = base + "models/red_cube_yolov11.onnx";
        image_save_path_ = base + "image_save";
        if(!fs::exists(image_save_path_)) fs::create_directories(image_save_path_);
    }

    void initialize_onnx_runtime() {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "Detector");
        Ort::SessionOptions opt;
        session_ = std::make_unique<Ort::Session>(*env_, model_path_.c_str(), opt);
        auto input_info = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        input_dims_ = input_info.GetShape();
        input_h_ = input_dims_[2]; input_w_ = input_dims_[3];
        input_name_ = session_->GetInputNameAllocated(0, allocator_).release();
        output_names_.push_back(session_->GetOutputNameAllocated(0, allocator_).release());
    }

    // --- 核心逻辑 ---

    void check_new_files() {
        for (const auto& entry : fs::directory_iterator(image_save_path_)) {
            std::string path = entry.path().string();
            if (path.find("_pose.txt") != std::string::npos) {
                std::string base_id = entry.path().stem().string(); // 例如 "0_17123456"
                if (processed_files_.find(base_id) == processed_files_.end()) {
                    if (process_data_group(base_id)) {
                        std::lock_guard<std::mutex> lock(processed_mutex_);
                        processed_files_.insert(base_id);
                        save_processed_record(base_id);
                    }
                }
            }
        }
    }

    bool process_data_group(const std::string& base_id) {
        RCLCPP_INFO(this->get_logger(), "开始解算数据组: %s", base_id.c_str());
        
        std::string pose_p = image_save_path_ + "/" + base_id + ".txt";
        std::string color_p = image_save_path_ + "/" + base_id + "_color.jpg";
        
        PoseData pd;
        if (!load_pose(pose_p, pd)) return false;

        // 1. 重新进行推理以获取准确的 BBox (因为第一部分没存 bbox 到 txt)
        cv::Mat color_img = cv::imread(color_p);
        if(color_img.empty()) return false;
        
        auto detections = run_yolo(color_img);
        if(detections.empty()) return false;

        // 2. 加载二进制点云
        std::vector<Eigen::Vector3f> cloud = load_binary_cloud(pd.cloud_path);
        if(cloud.empty()) return false;

        // 3. 处理每个检测到的目标
        for (size_t i = 0; i < detections.size(); ++i) {
            const auto& det = detections[i];
            if (det.class_id != target_class_id_) continue;

            // 投影筛选点云
            std::vector<Eigen::Vector3f> points_in_box;
            for (const auto& pt : cloud) {
                if (pt.z() <= 0.1f || pt.z() > 50.0f) continue;

                // 投影公式: u = (x*fx/z)+cx, v = (y*fy/z)+cy
                int u = static_cast<int>((pt.x() * fx_ / pt.z()) + cx_);
                int v = static_cast<int>((pt.y() * fy_ / pt.z()) + cy_);

                if (det.box.contains(cv::Point(u, v))) {
                    points_in_box.push_back(pt);
                }
            }

            if (points_in_box.empty()) continue;

            // 取中位数作为中心点 (Camera Optical Frame)
            std::sort(points_in_box.begin(), points_in_box.end(), [](const Eigen::Vector3f& a, const Eigen::Vector3f& b){
                return a.z() < b.z();
            });
            Eigen::Vector3f cam_pt_opt = points_in_box[points_in_box.size() / 2];

            // 4. 坐标变换 (Camera Optical -> Map)
            tf2::Vector3 world_pt = transform_to_world(cam_pt_opt, pd);

            // 5. 误差计算
            Waypoint nearest = find_nearest_gt(world_pt.x(), world_pt.y(), world_pt.z());
            float error = std::sqrt(std::pow(world_pt.x()-nearest.x, 2) + std::pow(world_pt.y()-nearest.y, 2));

            // 6. 保存与发布
            save_detailed_result(base_id, i, det, cam_pt_opt, world_pt, nearest, error, pd);
            publish_msg(det, cam_pt_opt, world_pt, pd);
        }

        return true;
    }

    tf2::Vector3 transform_to_world(const Eigen::Vector3f& cam_pt, const PoseData& pd) {
        // UAV位姿
        tf2::Vector3 drone_pos(pd.pos_x, pd.pos_y, pd.pos_z);
        tf2::Quaternion drone_q(pd.ori_x, pd.ori_y, pd.ori_z, pd.ori_w);

        // 相机外参固定补偿 (前10cm, 下5cm, Pitch 90度向下)
        tf2::Vector3 cam_offset_drone(0.1, 0, -0.05);
        tf2::Quaternion cam_q_drone; cam_q_drone.setRPY(0, 1.5708, 0);

        // 相机在世界坐标系的位置
        tf2::Vector3 cam_pos_world = drone_pos + tf2::quatRotate(drone_q, cam_offset_drone);
        // 相机在世界坐标系的姿态
        tf2::Quaternion cam_q_world = drone_q * cam_q_drone;

        // 观测点从相机系转到世界系
        // 注意：点云中的 x,y,z 是 OpenCV 标准 (z前, x右, y下)
        // 需匹配 ROS 相机坐标系 (x前, y左, z上)
        tf2::Vector3 pt_in_ros_cam(cam_pt.z(), -cam_pt.x(), -cam_pt.y());
        tf2::Vector3 pt_in_world = tf2::quatRotate(cam_q_world, pt_in_ros_cam) + cam_pos_world;

        return pt_in_world;
    }

    // --- 工具函数 ---

    bool load_pose(const std::string& path, PoseData& pd) {
        std::ifstream f(path); if(!f.is_open()) return false;
        std::string line;
        while(std::getline(f, line)) {
            if(line.find("位置(x,y,z):") != std::string::npos) 
                sscanf(line.c_str(), "位置(x,y,z): %f,%f,%f", &pd.pos_x, &pd.pos_y, &pd.pos_z);
            else if(line.find("姿态(四元数w,x,y,z):") != std::string::npos)
                sscanf(line.c_str(), "姿态(四元数w,x,y,z): %f,%f,%f,%f", &pd.ori_w, &pd.ori_x, &pd.ori_y, &pd.ori_z);
            else if(line.find("ROS时间戳:") != std::string::npos)
                sscanf(line.c_str(), "ROS时间戳: %ld %ld", &pd.ros_sec, &pd.ros_nsec);
            else if(line.find("点云数据路径:") != std::string::npos)
                pd.cloud_path = line.substr(line.find(": ")+2);
        }
        return true;
    }

    std::vector<Eigen::Vector3f> load_binary_cloud(const std::string& path) {
        std::vector<Eigen::Vector3f> cloud;
        std::ifstream f(path, std::ios::binary);
        if(!f.is_open()) return cloud;

        f.seekg(0, std::ios::end);
        size_t size = f.tellg();
        f.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(size);
        f.read(reinterpret_cast<char*>(buffer.data()), size);

        // 假设 PointCloud2 步长 32, x:0, y:4, z:8 (float32)
        for (size_t i = 0; i + 12 <= size; i += 32) {
            float x = *reinterpret_cast<float*>(&buffer[i]);
            float y = *reinterpret_cast<float*>(&buffer[i+4]);
            float z = *reinterpret_cast<float*>(&buffer[i+8]);
            cloud.push_back(Eigen::Vector3f(x, y, z));
        }
        return cloud;
    }

    std::vector<Detection> run_yolo(const cv::Mat& img) {
        // 预处理
        float s = std::min((float)input_w_/img.cols, (float)input_h_/img.rows);
        int nw = img.cols*s, nh = img.rows*s;
        int pw = (input_w_-nw)/2, ph = (input_h_-nh)/2;
        cv::Mat rs, pd;
        cv::resize(img, rs, cv::Size(nw, nh));
        cv::copyMakeBorder(rs, pd, ph, input_h_-nh-ph, pw, input_w_-nw-pw, cv::BORDER_CONSTANT, cv::Scalar(114,114,114));
        cv::cvtColor(pd, pd, cv::COLOR_BGR2RGB);
        pd.convertTo(pd, CV_32FC3, 1.0/255.0);

        std::vector<float> data(1*3*input_h_*input_w_);
        for(int c=0; c<3; ++c) for(int h=0; h<input_h_; ++h) for(int w=0; w<input_w_; ++w)
            data[c*input_h_*input_w_ + h*input_w_ + w] = pd.at<cv::Vec3f>(h,w)[c];

        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_t = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(), input_dims_.data(), input_dims_.size());
        auto outs = session_->Run(Ort::RunOptions{nullptr}, &input_name_, &input_t, 1, output_names_.data(), 1);

        // 后处理
        float* ptr = outs[0].GetTensorMutableData<float>();
        auto shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
        int rows = shape[2];
        std::vector<cv::Rect> boxes; std::vector<float> confs;
        for(int i=0; i<rows; ++i) {
            float conf = ptr[4*rows + i];
            if(conf > conf_threshold_) {
                float w = ptr[2*rows+i]/s, h = ptr[3*rows+i]/s;
                int x = (ptr[i]-ptr[2*rows+i]/2-pw)/s, y = (ptr[rows+i]-ptr[3*rows+i]/2-ph)/s;
                boxes.push_back(cv::Rect(x,y,w,h)); confs.push_back(conf);
            }
        }
        std::vector<int> idx; cv::dnn::NMSBoxes(boxes, confs, conf_threshold_, nms_threshold_, idx);
        std::vector<Detection> res;
        for(int i : idx) res.push_back({boxes[i], confs[i], target_class_id_, "red_cube"});
        return res;
    }

    Waypoint find_nearest_gt(float x, float y, float z) {
        float min_d = 1e9; Waypoint best = {"none", 0,0,0};
        for(const auto& wp : ground_truth_waypoints_) {
            float d = std::sqrt(std::pow(x-wp.x,2)+std::pow(y-wp.y,2));
            if(d < min_d) { min_d = d; best = wp; }
        }
        return best;
    }

    void save_detailed_result(const std::string& id, int idx, const Detection& det, const Eigen::Vector3f& cam, const tf2::Vector3& w, const Waypoint& gt, float err, const PoseData& pd) {
        std::string path = image_save_path_ + "/detection_result_" + id + "_" + std::to_string(idx) + ".txt";
        std::ofstream f(path);
        f << "点云解算结果汇报\n------------------\n";
        f << "目标类别: " << det.class_name << " | 置信度: " << det.confidence << "\n";
        f << "相机系坐标(m): " << cam.x() << ", " << cam.y() << ", " << cam.z() << "\n";
        f << "世界系坐标(m): " << w.x() << ", " << w.y() << ", " << w.z() << "\n";
        f << "最近参考点: " << gt.name << " (" << gt.x << "," << gt.y << ")\n";
        f << "水平距离误差(m): " << err << "\n";
        f << "解算时间: " << pd.ros_sec << "\n";
        f.close();
    }

    void publish_msg(const Detection& det, const Eigen::Vector3f& cam, const tf2::Vector3& w, const PoseData& pd) {
        auto msg = image_processing::msg::RedCubeDetection();
        msg.header.stamp.sec = pd.ros_sec;
        msg.header.stamp.nanosec = pd.ros_nsec;
        msg.header.frame_id = "map";
        msg.confidence = det.confidence;
        msg.cam_x = cam.x(); msg.cam_y = cam.y(); msg.cam_z = cam.z();
        msg.world_x = w.x(); msg.world_y = w.y(); msg.world_z = w.z();
        detection_pub_->publish(msg);
    }

    void load_processed_files() {
        std::ifstream f(image_save_path_ + "/processed_files.txt");
        std::string line;
        while(std::getline(f, line)) if(!line.empty()) processed_files_.insert(line);
    }

    void save_processed_record(const std::string& id) {
        std::ofstream f(image_save_path_ + "/processed_files.txt", std::ios::app);
        f << id << "\n";
    }
};

int main(int argc, char *argv[]) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<RedCubeDetectorNode>());
    rclcpp::shutdown();
    return 0;
}