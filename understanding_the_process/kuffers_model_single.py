from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import torch



def inference_from_file(model_path, image_path, device="cpu"):
    # 1. 빈 껍데기 모델 생성 및 가중치 로드
    # model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
    # model.load_state_dict(torch.load(model_path, map_location=device))
    # model.to(device)
    # model.eval()
    print(f"TorchScript 모델 로드 중: {model_path}")
    try:
        model = torch.jit.load(model_path, map_location=device)
        model.to(device)
        model.eval()  # 평가 모드 필수
    except Exception as e:
        print(f"모델 로드 실패! 경로를 확인하거나, TorchScript로 저장된 파일인지 확인하세요.\n에러: {e}")
        return

    # 2. 이미지 전처리 (학습 때와 동일하게 224x224 리사이즈)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # 이미지 열기
    try:
        image = Image.open(image_path).convert('RGB')
    except:
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        return

    # (C, H, W) -> (1, C, H, W) 배치 차원 추가
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 3. 예측
    with torch.no_grad():
        outputs = model(image_tensor)
        # 확률 계산 (0~100%)
        probs = F.softmax(outputs, dim=1)
        score, predicted_idx = torch.max(probs, 1)

    # --- 결과 해석 (중요: 폴더 순서에 따라 0, 1이 바뀜) ---
    # 보통 알파벳 순서입니다. (예: bad=0, good=1)
    # 헷갈리면 dataset.class_to_idx를 찍어보세요.
    class_names = ['클래스0 (Bad?)', '클래스1 (Good?)']

    result = class_names[predicted_idx.item()]
    confidence = score.item() * 100

    print(f"=== 결과: {image_path} ===")
    print(f"판정: {result}")
    print(f"확률: {confidence:.2f}%")


    return result

inference_from_file("model.pt", "D:\\understanding_the_process\kuffers\TestAll\\20171117_165357.338_src_fail_960x960.png", device="cpu")