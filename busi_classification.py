from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os
import torch
print(torch.__version__)
class BUSIDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.label_map = {'normal': 0, 'benign': 1, 'malignant': 2}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.data.iloc[idx]['filename'])
        image = Image.open(img_name).convert('RGB')
        label = self.label_map[self.data.iloc[idx]['label']]
        if self.transform:
            image = self.transform(image)
        return image, label

import torchvision.transforms as transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = BUSIDataset("train.csv", "../Breast Ultrasound Datasets/BUSI/images_with_normal", transform=transform)
test_dataset = BUSIDataset("test.csv", "../Breast Ultrasound Datasets/BUSI/images_with_normal", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "CPU")

# Load pre-trained weights the new way
weights = ResNet50_Weights.DEFAULT  # or .IMAGENET1K_V1 if you want the legacy version
model = resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, 3)  # 3 output classes
model = model.to(device)

import torch.optim as optim

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

def train_model(model, train_loader, epochs=5):
    print(" Starting training...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")
train_model(model, train_loader, epochs=10)


from sklearn.metrics import classification_report

def evaluate(model, loader, split="Test"):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for images, label in loader:
            images = images.to(device)
            outputs = model(images)
            preds += outputs.argmax(dim=1).cpu().tolist()
            labels += label.tolist()

    print(f"\n {split} Set Classification Report:\n")
    print(classification_report(labels, preds, target_names=['Normal', 'Benign', 'Malignant']))

evaluate(model, train_loader, split="Train")
evaluate(model, test_loader, split="Test")
torch.save(model.state_dict(), "resnet50_busi.pth")