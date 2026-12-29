cmake_minimum_required(VERSION 3.16)
project(HandCAD LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)   # DNN inference is very slow in Debug
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio dnn)

add_library(hand_tracker
  src/hand_tracker/palm_detector.cpp
  src/hand_tracker/hand_pose.cpp
  src/hand_tracker/hand_tracker.cpp
  src/hand_tracker/gesture.cpp)
target_include_directories(hand_tracker PUBLIC src)
target_link_libraries(hand_tracker PUBLIC ${OpenCV_LIBS})

add_executable(hand_demo src/main.cpp)
target_link_libraries(hand_demo PRIVATE hand_tracker)
