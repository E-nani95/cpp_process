import torch
from kuffers_model import load_dataset

def evaluate_model(model_path, test_loader, device="cpu"):
    print(f"[{model_path}] 모델을 불러오는 중...")

    # 1. 빈 껍데기 모델 생성 (구조는 학습 때와 똑같아야 함)
    # model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
    #
    # # 2. 저장된 가중치(.pt) 로드
    # # map_location=device: 저장된 장소(GPU/CPU)에 상관없이 현재 장치로 불러옴
    # model.load_state_dict(torch.load(model_path, map_location=device))
    # model.to(device)
    # model.eval()  # 평가 모드 (필수)

    try:
        model = torch.jit.load(model_path, map_location=device)
        model.to(device)
        model.eval()  # 평가 모드 (필수)
    except Exception as e:
        print(f"모델 로드 실패! 에러: {e}")
        return 0

    correct = 0
    total = 0

    print("--- 전체 성능 평가 시작 ---")

    with torch.no_grad():  # 기록 중지
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            # 확률이 가장 높은 클래스 선택 (0 또는 1)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"전체 {total}개 중 {correct}개 정답")
    print(f"최종 정확도: {accuracy:.2f}%")

    return accuracy


image_dir="D:\\understanding_the_process\\kuffers\\TestSet"

test_loader,_=load_dataset(image_dir)
evaluate_model("model.pt", test_loader, device="cpu")