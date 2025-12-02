import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
import timm

import  numpy as np
from PIL import Image

def load_dataset(data_dir, image_size=224, batch_size=16):
    transform = transforms.Compose([
        transforms.Resize((image_size,image_size)),
        transforms.ToTensor()
    ])
    dataset=datasets.ImageFolder(root=data_dir, transform=transform)
    dataset_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return  dataset_loader, dataset.class_to_idx


def train_model(model, train_loader, save_path, epoch=10, lr=0.01, device="cpu"):
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion=nn.CrossEntropyLoss()

    for epochs in range(epoch):
        running_loss=0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs=model(images)
            loss=criterion(outputs,labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epochs+1}/{epoch}. Loss: {running_loss:.4f}")

    # torch.save(model.state_dict(), save_path)
    model.eval()
    dummy_input = torch.rand(1, 3, 224, 224).to(device)
    traced_script_module = torch.jit.trace(model, dummy_input)
    traced_script_module.save(save_path)
    print(f"모델이 '{save_path}'로 저장되었습니다!")




if __name__ == "__main__":
    model=timm.create_model('efficientnet_b0', pretrained=True, num_classes=2)

    image_dir="D:\\understanding_the_process\\kuffers\\TrainSet"
    # save_path="D:\\understanding_the_process\\model.pth"
    save_path="D:\\understanding_the_process\\model.pt"

    images,image_idx=load_dataset(image_dir)


    train_model(model, images, save_path, epoch=10, lr=0.01, device="cpu")


# 불러오기
'''
import timm
import torch

# 1. 똑같은 모델 구조(껍데기) 생성
loaded_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)

# 2. 저장된 가중치(내용물) 불러오기
weights = torch.load('efficientnet_ad.pt')

# 3. 껍데기에 가중치 입히기
loaded_model.load_state_dict(weights)

# 4. 평가 모드로 전환 (필수!)
loaded_model.eval()

print("모델 로드 완료! 이제 예측에 사용할 수 있습니다.")

'''