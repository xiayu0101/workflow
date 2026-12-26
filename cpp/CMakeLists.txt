cmake_minimum_required(VERSION 3.16)
project(workflow_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

find_package(Threads REQUIRED)

# 静态链接 C/C++ 运行时（MinGW：libgcc / libstdc++ / winpthread）：
# 生成的 exe 与插件 DLL 不依赖编译器运行库 DLL，整个目录可拷到其他同架构 Windows 机器直接运行。
if(MINGW)
  add_link_options(-static -static-libgcc -static-libstdc++)
endif()

# ---------------- 框架静态库 ----------------
add_library(wf_core STATIC
  core/json.cpp
  core/logger.cpp
  core/paths.cpp
  core/queue.cpp
  core/plugin_manager.cpp
  core/graph.cpp
  core/framehub.cpp
)
target_include_directories(wf_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(wf_core PUBLIC Threads::Threads)
if(UNIX)
  target_link_libraries(wf_core PUBLIC ${CMAKE_DL_LIBS})
endif()

# ---------------- 命令行运行器 ----------------
add_executable(wfrun apps/wfrun/main.cpp)
target_link_libraries(wfrun PRIVATE wf_core)

# ---------------- Web 后端（对接网页前端） ----------------
add_executable(wfserve apps/wfserve/main.cpp apps/wfserve/httpd.cpp)
target_link_libraries(wfserve PRIVATE wf_core)
if(WIN32)
  target_link_libraries(wfserve PRIVATE ws2_32)
endif()

# ---------------- 插件（共享库；Windows .dll / Linux .so） ----------------
function(wf_add_plugin name src)
  add_library(${name} SHARED ${src})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
  )
  target_compile_definitions(${name} PRIVATE WF_BUILD_PLUGIN)
  set_target_properties(${name} PROPERTIES PREFIX "" OUTPUT_NAME "${name}")
endfunction()

wf_add_plugin(wf_plugin_source_synthetic plugins/source_synthetic/source_synthetic.cpp)
wf_add_plugin(wf_plugin_proc_gray plugins/proc_gray/proc_gray.cpp)
wf_add_plugin(wf_plugin_proc_invert plugins/proc_invert/proc_invert.cpp)
wf_add_plugin(wf_plugin_sink_stats plugins/sink_stats/sink_stats.cpp)
wf_add_plugin(wf_plugin_sink_ppm plugins/sink_ppm/sink_ppm.cpp)

# ---- 对接网页前端的 4 个插件（节点类型名/参数与 Python 版一致，可直接跑前端导出的配置）----
wf_add_plugin(wf_plugin_source_camera plugins/source_camera/source_camera.cpp)
if(WIN32)
  # MinGW 未自带 mfreadwrite 导入库，项目 third_party/mf 下用 dlltool 生成（系统自带 mfreadwrite.dll）
  target_link_directories(wf_plugin_source_camera PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mf)
  target_link_libraries(wf_plugin_source_camera PRIVATE mfplat mf mfreadwrite mfuuid ole32)
endif()

wf_add_plugin(wf_plugin_detect_onnx plugins/detect_onnx/detect_onnx.cpp)
target_include_directories(wf_plugin_detect_onnx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include)

wf_add_plugin(wf_plugin_proc_tracker plugins/proc_tracker/proc_tracker.cpp)

wf_add_plugin(wf_plugin_sink_webdisplay plugins/sink_webdisplay/sink_webdisplay.cpp)
target_include_directories(wf_plugin_sink_webdisplay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb)
if(WIN32)
  target_link_libraries(wf_plugin_sink_webdisplay PRIVATE gdiplus ole32)
endif()

wf_add_plugin(wf_plugin_sam3_segment plugins/sam3_segment/sam3_segment.cpp)
target_include_directories(wf_plugin_sam3_segment PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include)
target_link_libraries(wf_plugin_sam3_segment PRIVATE wf_core)

wf_add_plugin(wf_plugin_yoloe_segment plugins/yoloe_segment/yoloe_segment.cpp)
target_include_directories(wf_plugin_yoloe_segment PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include)
target_link_libraries(wf_plugin_yoloe_segment PRIVATE wf_core)

# ---------------- 可移植发布目录 dist/ ----------------
set(WF_PLUGIN_TARGETS
  wf_plugin_source_synthetic
  wf_plugin_proc_gray
  wf_plugin_proc_invert
  wf_plugin_sink_stats
  wf_plugin_sink_ppm
  wf_plugin_source_camera
  wf_plugin_detect_onnx
  wf_plugin_proc_tracker
  wf_plugin_sink_webdisplay
  wf_plugin_sam3_segment
  wf_plugin_yoloe_segment
)
install(TARGETS wfrun wfserve RUNTIME DESTINATION .)
install(TARGETS ${WF_PLUGIN_TARGETS}
  LIBRARY DESTINATION plugins
  RUNTIME DESTINATION plugins
)
# 共享前端（仓库根目录 frontend/，双后端共用同一套页面）
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../frontend/ DESTINATION web)
# 运行时依赖（Windows: onnxruntime + MSVC 运行库；Linux: 可把 libonnxruntime.so 放 third_party/runtime/）
install(DIRECTORY third_party/runtime/ DESTINATION libs OPTIONAL)
install(DIRECTORY config/ DESTINATION config)
install(FILES README_PORTABLE.txt DESTINATION . RENAME README.txt)
if(WIN32)
  install(FILES run_demo.bat DESTINATION .)
else()
  install(PROGRAMS run_demo.sh DESTINATION .)
endif()
# 示例模型（存在才安装；放最后，拷贝大模型耗时且失败不影响上面的文件）
install(DIRECTORY models/ DESTINATION models OPTIONAL PATTERN "*.part" EXCLUDE)
