


cmake_minimum_required (VERSION 3.8)
project ("cpp_test_real")

# 2. [중요] 라이브러리 경로 설정 (본인 경로에 맞게 수정 필수!)
# 예: C:/Libs/libtorch/share/cmake/Torch
# set(Torch_DIR "C:/Libs/libtorch/share/cmake/Torch") 
set(Torch_DIR "D:/cpp_test_real/ptorch/share/cmake/Torch") 

# 예: C:/Libs/opencv/build
# set(OpenCV_DIR "C:/Libs/opencv/build")
set(OpenCV_DIR "D:/cpp_test_real/opencv/opencv/build")

# 3. 패키지 찾기
find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)

# 4. 실행 파일 만들기 (main.cpp가 소스코드 파일명)
add_executable (cpp_cmake "source_test.cpp")

# 5. 라이브러리 연결
target_link_libraries(cpp_cmake "${TORCH_LIBRARIES}" "${OpenCV_LIBS}")

# C++ 표준 설정 (C++14 이상 필요)
set_property(TARGET cpp_cmake PROPERTY CXX_STANDARD 17)