#include <torch/script.h> // LibTorch (모델 로드용)
#include <torch/torch.h>  // LibTorch (텐서 연산용)
#include <opencv2/opencv.hpp> // OpenCV (이미지 처리용)
#include <iostream>
#include <memory>
#include <string>


using namespace std;
// 추론 함수 정의
void inference_from_file(std::string model_path, std::string image_path, torch::DeviceType device_type = torch::kCPU) {

    // 1. 모델 로드 (Python의 torch.jit.load 대응)
    torch::jit::script::Module module;
    try {
        std::cout << "TorchScript 모델 로드 중: " << model_path << std::endl;
        module = torch::jit::load(model_path);
        module.to(device_type);
        module.eval(); // 평가 모드
    }
    catch (const c10::Error& e) {
        std::cerr << "모델 로드 실패! 경로를 확인하세요.\n에러: " << e.msg() << std::endl;
        return;
    }

    // 2. 이미지 로드 및 전처리 (Python의 PIL + transforms 대응)
    // OpenCV는 기본적으로 BGR로 읽으므로 RGB로 변환해야 함
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cout << "이미지를 찾을 수 없습니다: " << image_path << std::endl;
        return;
    }

    // (1) 색상 변환 (BGR -> RGB)
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    // (2) 크기 조절 (Resize 224x224)
    cv::resize(image, image, cv::Size(224, 224));

    // (3) 정규화 (0~255 숫자를 0~1 실수로 변환)
    image.convertTo(image, CV_32F, 1.0 / 255.0);

    // (4) 텐서 변환 (Mat -> Tensor)
    // 현재 image는 [224, 224, 3] 크기임
    torch::Tensor input_tensor = torch::from_blob(image.data, { 1, 224, 224, 3 });

    // (5) 차원 변경 (HWC -> CHW) 
    // PyTorch 모델은 [Batch, Channel, Height, Width] 순서를 원함
    input_tensor = input_tensor.permute({ 0, 3, 1, 2 });

    // 장치로 이동 (CPU or GPU)
    input_tensor = input_tensor.to(device_type);

    // 3. 예측 (Inference)
    torch::NoGradGuard no_grad; // Python의 with torch.no_grad(): 대응

    // 모델에 입력을 넣을 때는 vector 형태여야 함
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input_tensor);

    at::Tensor output = module.forward(inputs).toTensor();

    // 4. 결과 해석 (Softmax & Argmax)
    at::Tensor probs = torch::nn::functional::softmax(output, torch::nn::functional::SoftmaxFuncOptions(1));

    // 가장 높은 확률과 인덱스 찾기
    auto max_result = probs.max(1);
    auto score = std::get<0>(max_result).item<float>(); // 확률값
    auto index = std::get<1>(max_result).item<int>();   // 클래스 인덱스

    // 클래스 이름 (C++ string array)
    std::string class_names[] = { "클래스0 (Bad)", "클래스1 (Good)" };
    std::string result = class_names[index];
    float confidence = score * 100.0;

    // 출력
    std::cout << "=== 결과: " << image_path << " ===" << std::endl;
    std::cout << "판정: " << result << std::endl;
    // 소수점 2자리 출력 설정
    std::cout << std::fixed;
    std::cout.precision(2);
    std::cout << "확률: " << confidence << "%" << std::endl;
}

int main() {
    // 경로 설정 (Windows 경로 주의: \\ 두 번 써야 함)
    std::string model_path = "D:/understanding_the_process/model.pt";
    std::string img_path = "D:/understanding_the_process/kuffers/TestAll/20171117_165357.338_src_fail_960x960.png";

    inference_from_file(model_path, img_path, torch::kCPU);
    system("pause");
    return 0;
}