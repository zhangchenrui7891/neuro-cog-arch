cmake_minimum_required(VERSION 3.16)
project(NeuroCognitiveArch VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -pthread")

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(neuro_cog_arch
    src/main.cpp
)

target_link_libraries(neuro_cog_arch PRIVATE pthread)
