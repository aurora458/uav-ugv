#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "cv_bridge/cv_bridge.h"
#include "message_filters/subscriber.h"
#include "message_filters/synchronizer.h"
#include "message_filters/sync_policies/approximate_time.h"
#include "opencv4/opencv2/opencv.hpp"
#include "onnxruntime_cxx_api.h"
#include "ament_index_cpp/get_package_prefix.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include <filesystem>
#include <string>
#include <vector>
#include <fstream>
#include <iomanip>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

// 同步策略：彩色图 + 点云 + 位姿
typedef message_filters::sync_policies::ApproximateTime<
    sensor_msgs::msg::Image,
    sensor_msgs::msg::PointCloud2,
    geometry_msgs::msg::PoseStamped>
    ImageCloudPoseSyncPolicy;

class YoloDetectorNode : public rclcpp::Node
{
public:
    struct Detection {
        cv::Rect box;
        float confidence;
        int class_id;
        std::string class_name;
    };

    YoloDetectorNode() : Node("yolo_detector_node")
    {
        RCLCPP_INFO(this->get_logger(), "正在初始化YOLO点云采集节点...");

        // 参数初始化
        std::string package_prefix = ament_index_cpp::get_package_prefix("image_processing");
        std::string package_path = package_prefix.substr(0, package_prefix.find("/install/")) + "/src/image_processing/";
        
        this->declare_parameter<std::string>("image_save_path", "image_save/");
        std::string rel_save_path;
        this->get_parameter("image_save_path", rel_save_path);
        image_save_path_ = package_path + rel_save_path;

        this->declare_parameter<std::string>("model_path", "models/red_cube_yolov11.onnx");
        std::string model_rel_path;
        this->get_parameter("model_path", model_rel_path);
        std::string model_path = package_path + model_rel_path;

        this->declare_parameter<float>("confidence_threshold", 0.5f);
        this->get_parameter("confidence_threshold", conf_threshold_);
        this->declare_parameter<int>("target_class_id", 0);
        this->get_parameter("target_class_id", target_class_id_);

        if (!fs::exists(image_save_path_)) fs::create_directories(image_save_path_);

        // 初始化ONNX
        init_onnx_runtime(model_path);

        // 订阅器
        color_sub_.subscribe(this, "/camera/image_raw", rmw_qos_profile_sensor_data);
        cloud_sub_.subscribe(this, "/camera/points", rmw_qos_profile_sensor_data); // 切换为点云话题
        pose_sub_.subscribe(this, "/drone/pose", rmw_qos_profile_sensor_data);

        sync_ = std::make_shared<message_filters::Synchronizer<ImageCloudPoseSyncPolicy>>(
            ImageCloudPoseSyncPolicy(50), color_sub_, cloud_sub_, pose_sub_);
        sync_->registerCallback(std::bind(&YoloDetectorNode::synchronized_callback, this, 
            std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

        last_save_time_ = std::chrono::steady_clock::now();
        image_count_ = 0;
        RCLCPP_INFO(this->get_logger(), "YOLO点云采集节点就绪。保存目录: %s", image_save_path_.c_str());
    }

private:
    void synchronized_callback(
        const sensor_msgs::msg::Image::ConstSharedPtr &color_msg,
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg,
        const geometry_msgs::msg::PoseStamped::ConstSharedPtr &pose_msg)
    {
        auto now = std::chrono::steady_clock::now();
        if (now - last_save_time_ < 1s) return; // 1秒限频

        try {
            cv_bridge::CvImagePtr cv_color = cv_bridge::toCvCopy(color_msg, "bgr8");
            float scale; int pw, ph;
            cv::Mat input = preprocess_image(cv_color->image, scale, pw, ph);
            auto outputs = infer(input);
            auto detections = postprocess(outputs, cv_color->image.cols, cv_color->image.rows, scale, pw, ph);

            bool found = false;
            Detection target;
            for (const auto &d : detections) {
                if (d.class_id == target_class_id_) {
                    target = d;
                    found = true;
                    break;
                }
            }

            if (found) {
                last_save_time_ = now;
                save_data(color_msg, cv_color->image, cloud_msg, pose_msg, target);
            }
        } catch (const std::exception &e) {
            RCLCPP_ERROR(this->get_logger(), "回调处理错误: %s", e.what());
        }
    }

    void save_data(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg, const cv::Mat &color,
                   const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg,
                   const geometry_msgs::msg::PoseStamped::ConstSharedPtr &pose_msg,
                   const Detection &det)
    {
        std::string ts = std::to_string(img_msg->header.stamp.sec) + "_" + std::to_string(img_msg->header.stamp.nanosec / 1000000);
        std::string base = image_save_path_ + "/" + std::to_string(image_count_) + "_" + ts;

        // 1. 保存彩色图
        cv::imwrite(base + "_color.jpg", color);

        // 2. 保存结果图
        cv::Mat res = color.clone();
        cv::rectangle(res, det.box, cv::Scalar(0,255,0), 2);
        cv::imwrite(base + "_result.jpg", res);

        // 3. 保存点云 (二进制格式)
        std::string cloud_path = base + "_cloud.bin";
        std::ofstream cloud_file(cloud_path, std::ios::binary);
        cloud_file.write(reinterpret_cast<const char*>(cloud_msg->data.data()), cloud_msg->data.size());
        cloud_file.close();

        // 4. 保存位姿文本 (保持原格式，深度值设为-1表示待点云处理)
        std::ofstream pose_file(base + "_pose.txt");
        pose_file << "图像时间戳: " << ts << "\n";
        pose_file << "ROS时间戳: " << img_msg->header.stamp.sec << " " << img_msg->header.stamp.nanosec << "\n";
        pose_file << "位置(x,y,z): " << pose_msg->pose.position.x << "," << pose_msg->pose.position.y << "," << pose_msg->pose.position.z << "\n";
        pose_file << "姿态(四元数w,x,y,z): " << pose_msg->pose.orientation.w << "," << pose_msg->pose.orientation.x << "," << pose_msg->pose.orientation.y << "," << pose_msg->pose.orientation.z << "\n";
        pose_file << "目标像素坐标: (" << det.box.x + det.box.width/2 << "," << det.box.y + det.box.height/2 << ")\n";
        pose_file << "目标深度值(米): -1.000\n"; // 占位
        pose_file << "点云数据路径: " << cloud_path << "\n";
        pose_file.close();

        RCLCPP_INFO(this->get_logger(), "✓ 数据集已保存 #%zu", image_count_++);
    }

    // --- ONNX推理/预处理相关 (精简版，逻辑同前) ---
    void init_onnx_runtime(const std::string &p) {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "Yolo");
        Ort::SessionOptions opt;
        session_ = std::make_unique<Ort::Session>(*env_, p.c_str(), opt);
        auto input_info = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        input_dims_ = input_info.GetShape();
        input_h_ = input_dims_[2]; input_w_ = input_dims_[3];
        allocator_ = std::make_unique<Ort::AllocatorWithDefaultOptions>();
        input_name_ = session_->GetInputNameAllocated(0, *allocator_).release();
        output_name_ = session_->GetOutputNameAllocated(0, *allocator_).release();
    }

    cv::Mat preprocess_image(const cv::Mat &img, float &s, int &pw, int &ph) {
        s = std::min((float)input_w_/img.cols, (float)input_h_/img.rows);
        int nw = img.cols * s, nh = img.rows * s;
        pw = (input_w_-nw)/2; ph = (input_h_-nh)/2;
        cv::Mat rs, pd;
        cv::resize(img, rs, cv::Size(nw, nh));
        cv::copyMakeBorder(rs, pd, ph, input_h_-nh-ph, pw, input_w_-nw-pw, cv::BORDER_CONSTANT, cv::Scalar(114,114,114));
        cv::Mat rgb; cv::cvtColor(pd, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(rgb, CV_32FC3, 1.0/255.0);
        return rgb;
    }

    std::vector<Ort::Value> infer(const cv::Mat &img) {
        std::vector<float> data(1*3*input_h_*input_w_);
        for(int c=0; c<3; ++c) for(int h=0; h<input_h_; ++h) for(int w=0; w<input_w_; ++w)
            data[c*input_h_*input_w_ + h*input_w_ + w] = img.at<cv::Vec3f>(h,w)[c];
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(), input_dims_.data(), input_dims_.size());
        return session_->Run(Ort::RunOptions{nullptr}, &input_name_, &input_tensor, 1, &output_name_, 1);
    }

    std::vector<Detection> postprocess(std::vector<Ort::Value> &outs, int ow, int oh, float s, int pw, int ph) {
        float *ptr = outs[0].GetTensorMutableData<float>();
        auto shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
        int rows = shape[2], cols = shape[1];
        std::vector<cv::Rect> boxes; std::vector<float> confs;
        for(int i=0; i<rows; ++i) {
            float conf = ptr[4*rows + i];
            if(conf > conf_threshold_) {
                float cx = ptr[i], cy = ptr[rows+i], w = ptr[2*rows+i], h = ptr[3*rows+i];
                int x = (cx - w/2 - pw)/s, y = (cy - h/2 - ph)/s;
                boxes.push_back(cv::Rect(x, y, w/s, h/s)); confs.push_back(conf);
            }
        }
        std::vector<int> idx; cv::dnn::NMSBoxes(boxes, confs, conf_threshold_, 0.45f, idx);
        std::vector<Detection> res;
        for(int i : idx) res.push_back({boxes[i], confs[i], target_class_id_, "red_cube"});
        return res;
    }

    message_filters::Subscriber<sensor_msgs::msg::Image> color_sub_;
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> cloud_sub_;
    message_filters::Subscriber<geometry_msgs::msg::PoseStamped> pose_sub_;
    std::shared_ptr<message_filters::Synchronizer<ImageCloudPoseSyncPolicy>> sync_;
    
    std::string image_save_path_;
    float conf_threshold_;
    int target_class_id_;
    int input_w_, input_h_;
    std::vector<int64_t> input_dims_;
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::AllocatorWithDefaultOptions> allocator_;
    const char *input_name_, *output_name_;
    std::chrono::steady_clock::time_point last_save_time_;
    size_t image_count_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<YoloDetectorNode>());
    rclcpp::shutdown();
    return 0;
}