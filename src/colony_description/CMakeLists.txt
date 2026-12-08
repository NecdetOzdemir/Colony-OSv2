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
    scripts/generate_map.py
    scripts/generate_world.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  FILES
    scripts/burger_model.py
    scripts/gazebo_utils.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_colony_description test/)
endif()

ament_package()
