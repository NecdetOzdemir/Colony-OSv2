cmake_minimum_required(VERSION 3.8)
project(colony_description)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY worlds models maps scripts
  DESTINATION share/${PROJECT_NAME}
  OPTIONAL
)

install(
  PROGRAMS
    scripts/box_spawner.py
    scripts/spawn_robots.py
    scripts/burger_model.py
    scripts/delete_entity_service.py
    scripts/set_entity_pose_service.py
    scripts/generate_map.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
