cmake_minimum_required(VERSION 3.8)
project(image_processing)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ========== 强制覆盖 NumPy 路径 ==========
unset(NUMPY_INCLUDE_DIR CACHE)
set(NUMPY_INCLUDE_DIR "/usr/local/lib/python3.10/dist-packages/numpy/core/include" CACHE PATH "NumPy include directory")
include_directories(SYSTEM ${NUMPY_INCLUDE_DIR})
set(rosidl_generator_py_INCLUDE_DIRS ${NUMPY_INCLUDE_DIR} CACHE PATH "rosidl numpy include")

# 修复库冲突
set(CMAKE_INSTALL_RPATH "/usr/lib/x86_64-linux-gnu")
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --------------------------------------------------------------------------
# 1. 依赖包
# --------------------------------------------------------------------------
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core dnn imgproc highgui)
find_package(ament_index_cpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(CURL REQUIRED)
find_package(TIFF REQUIRED)
find_package(rmf_custom_tasks_self REQUIRED)

# === 【修改1：新增 PCL 相关查找】 ===
find_package(PCL REQUIRED)
find_package(pcl_conversions REQUIRED)
# =================================

# --------------------------------------------------------------------------
# 2. 自定义消息生成
# --------------------------------------------------------------------------
find_package(rosidl_default_generators REQUIRED)
set(msg_files "msg/RedCubeDetection.msg")
rosidl_generate_interfaces(${PROJECT_NAME} ${msg_files} DEPENDENCIES std_msgs geometry_msgs)
ament_export_dependencies(rosidl_default_runtime)

# --------------------------------------------------------------------------
# 3. 包含目录与库路径
# --------------------------------------------------------------------------
# === 【修改2：添加 PCL 包含目录和 ONNX】 ===
include_directories(
  /usr/local/onnxruntime/include
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
link_directories(/usr/local/onnxruntime/lib)
add_definitions(${PCL_DEFINITIONS})
# =================================

# --------------------------------------------------------------------------
# 4. 通用 ROS 依赖列表
# --------------------------------------------------------------------------
set(COMMON_DEPENDENCIES
  rclcpp
  sensor_msgs
  cv_bridge
  OpenCV
  ament_index_cpp
  std_msgs
  geometry_msgs
  message_filters
  px4_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
  visualization_msgs
  CURL
  TIFF
  pcl_conversions  # 【修改3：添加 pcl_conversions 到 ROS 依赖】
)

# --------------------------------------------------------------------------
# 5. 获取类型支持目标
# --------------------------------------------------------------------------
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)

# --------------------------------------------------------------------------
# 6. 可执行文件定义
# --------------------------------------------------------------------------
add_executable(red_cube_capture_node src/red_cube_capture_node.cpp)
add_executable(red_cube_detector_node src/red_cube_detector_node.cpp)
add_executable(image_capture_node src/image_capture_node.cpp)
add_executable(red_cube_tracker_node src/red_cube_tracker_node.cpp)
add_executable(red_cube_capture_node_xml src/red_cube_capture_node_xml.cpp)
add_executable(red_cube_detector_node_xml src/red_cube_detector_node_xml.cpp)
add_executable(auto_send_waypoints src/auto_send_waypoints.cpp)
add_executable(auto_send_waypoints_true src/auto_send_waypoints_true.cpp)

# --------------------------------------------------------------------------
# 7. 为各节点添加依赖和链接
# --------------------------------------------------------------------------

# 针对包含 PCL 处理的两个核心节点进行重点配置

# 配置 Capture 节点 (保存点云的节点)
ament_target_dependencies(red_cube_capture_node_xml ${COMMON_DEPENDENCIES})
target_link_libraries(red_cube_capture_node_xml
  ${OpenCV_LIBRARIES}
  ${PCL_LIBRARIES}       # 【修改4：链接 PCL 库】
  onnxruntime
  ${CURL_LIBRARIES}
  ${TIFF_LIBRARIES}
  "${cpp_typesupport_target}"
)

# 配置 Detector 节点 (读取点云并解算的节点)
ament_target_dependencies(red_cube_detector_node_xml ${COMMON_DEPENDENCIES})
target_link_libraries(red_cube_detector_node_xml
  ${OpenCV_LIBRARIES}
  ${PCL_LIBRARIES}       # 【修改5：链接 PCL 库】
  onnxruntime
  ${CURL_LIBRARIES}
  ${TIFF_LIBRARIES}
  "${cpp_typesupport_target}"
)

# 其他节点保持基本配置（如果也爆红，请同样添加 ${PCL_LIBRARIES}）
ament_target_dependencies(red_cube_capture_node ${COMMON_DEPENDENCIES})
target_link_libraries(red_cube_capture_node ${OpenCV_LIBRARIES} onnxruntime "${cpp_typesupport_target}")

ament_target_dependencies(red_cube_detector_node ${COMMON_DEPENDENCIES})
target_link_libraries(red_cube_detector_node ${OpenCV_LIBRARIES} onnxruntime "${cpp_typesupport_target}")

ament_target_dependencies(image_capture_node ${COMMON_DEPENDENCIES})
target_link_libraries(image_capture_node ${OpenCV_LIBRARIES} "${cpp_typesupport_target}")

ament_target_dependencies(red_cube_tracker_node ${COMMON_DEPENDENCIES})
target_link_libraries(red_cube_tracker_node ${OpenCV_LIBRARIES} "${cpp_typesupport_target}")

ament_target_dependencies(auto_send_waypoints rclcpp rmf_custom_tasks_self)
target_link_libraries(auto_send_waypoints "${cpp_typesupport_target}")

ament_target_dependencies(auto_send_waypoints_true rclcpp rmf_custom_tasks_self)
target_link_libraries(auto_send_waypoints_true "${cpp_typesupport_target}")

# --------------------------------------------------------------------------
# 8. 安装
# --------------------------------------------------------------------------
install(TARGETS
  red_cube_capture_node red_cube_detector_node image_capture_node
  red_cube_tracker_node red_cube_capture_node_xml red_cube_detector_node_xml
  auto_send_waypoints auto_send_waypoints_true 
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY models/ DESTINATION share/${PROJECT_NAME}/models)
install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/rosidl_generator_py/${PROJECT_NAME} DESTINATION lib/python3.10/site-packages)

ament_package()