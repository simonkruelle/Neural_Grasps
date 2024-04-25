cmake_minimum_required(VERSION 3.1)
project(graspnerf)

find_package(catkin REQUIRED COMPONENTS
  std_msgs
  geometry_msgs
  sensor_msgs
  message_generation
  vision_data_generator
)

catkin_python_setup()

add_message_files(
  FILES
  GraspConfig.msg
)

add_service_files(
  FILES
  GetMapCloud.srv
  GetSceneCloud.srv
  PredictGrasps.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS message_runtime std_msgs geometry_msgs sensor_msgs vision_data_generator
)
