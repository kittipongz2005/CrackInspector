cmake_minimum_required(VERSION 3.16)
project(CrackInspector VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui imgcodecs ml)

add_executable(crack_inspector
    src/main.cpp
    src/detector.cpp
    src/dataset.cpp
    src/classifier.cpp
    src/dashboard.cpp
)

target_include_directories(crack_inspector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(crack_inspector PRIVATE
    ${OpenCV_LIBS}
)

if(MSVC)
    target_compile_options(crack_inspector PRIVATE /W4)
else()
    target_compile_options(crack_inspector PRIVATE -Wall -Wextra -Wpedantic)
endif()
