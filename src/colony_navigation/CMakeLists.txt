cmake_minimum_required(VERSION 3.8)
project(colony_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
  OPTIONAL
)

install(
  PROGRAMS
    scripts/generate_nav2_params.py
    scripts/tf_relay.py
    scripts/send_fleet_goals.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
