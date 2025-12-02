import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import timm
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import cv2  # [추가] 이미지 처리를 위해 필요

# [추가] Grad-CAM 관련 라이브러리
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def inference_gradcam(model_path, image_path, device="cpu"):
    # 1. 모델 로드 (기존과 동일)
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # --- [변경 1] 이미지 전처리 방식 ---
    # Grad-CAM은 '모델에 넣을 텐서'와 '그림 그릴 배경 이미지(Numpy)'가 둘 다 필요합니다.
    # 그래서 PIL 대신 OpenCV(cv2)를 사용하여 두 가지 포맷을 동시에 만듭니다.

    # 이미지 읽기
    img = cv2.imread(image_path)
    if img is None:
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 색상 순서 변경
    img = cv2.resize(img, (224, 224))  # 크기 224x224로 통일

    # (A) 그림 그리기용 배경 이미지 (0~1 사이 값인 float32로 변환)
    rgb_img_float = np.float32(img) / 255.0

    # (B) 모델 입력용 텐서 (차원 변경: HWC -> CHW -> 1CHW)
    input_tensor = torch.from_numpy(rgb_img_float).permute(2, 0, 1).unsqueeze(0).to(device)

    # 2. 모델 예측 (기존과 동일)
    with torch.no_grad():  # 예측할 때는 Grad 끔
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        score, predicted_idx = torch.max(probs, 1)

    # 결과 텍스트 준비
    class_names = ['Bad (불량)', 'Good (정상)']  # 순서는 데이터셋에 맞게 확인 필요
    result_text = class_names[predicted_idx.item()]
    confidence = score.item() * 100

    print(f"=== 결과: {image_path} ===")
    print(f"판정: {result_text}")
    print(f"확률: {confidence:.2f}%")

    # --- [변경 2] 시각화 부분을 Grad-CAM 생성으로 교체 ---

    # (1) Grad-CAM 도구 설정 (EfficientNet의 마지막 층인 conv_head를 타겟으로 함)
    target_layers = [model.conv_head]
    cam = GradCAM(model=model, target_layers=target_layers)

    # (2) 히트맵 생성 (targets=None이면 알아서 예측된 클래스를 기준으로 그림)
    # 여기서는 with torch.no_grad()를 쓰면 안됩니다! (기울기를 계산해야 하므로)
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)
    grayscale_cam = grayscale_cam[0, :]

    # (3) 원본 이미지에 히트맵 덧씌우기
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

    # (4) 화면에 띄우기
    plt.figure(figsize=(8, 8))
    plt.imshow(visualization)  # 원본 이미지(img) 대신 히트맵 이미지(visualization)를 넣음

    # 제목 색상 설정
    title_color = 'red' if predicted_idx.item() == 0 else 'blue'

    plt.title(f"Result: {result_text} ({confidence:.2f}%)",
              fontsize=15, color=title_color, fontweight='bold')
    plt.axis('off')
    plt.show()

    return result_text


# --- 실행 ---
path = "D:\\understanding_the_process\kuffers\TestAll\\20171120_102900.731_src_pass_960x960.png"
inference_gradcam("model.pth", path, device="cpu")