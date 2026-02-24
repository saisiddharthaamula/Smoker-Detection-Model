import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

# Step 1: Automatically split the dataset (80% train, 10% val, 10% test)
def split_dataset(base_path='DATA SET', output_path='data_split', split_ratio=(0.8, 0.1, 0.1)):
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    os.makedirs(output_path)

    for cls in ['Smokers', 'Non-Smoker']:
        files = os.listdir(os.path.join(base_path, cls))
        random.shuffle(files)
        n = len(files)
        n_train = int(n * split_ratio[0])
        n_val = int(n * split_ratio[1])

        splits = {
            'train': files[:n_train],
            'val': files[n_train:n_train+n_val],
            'test': files[n_train+n_val:]
        }

        for split in splits:
            split_dir = os.path.join(output_path, split, cls)
            os.makedirs(split_dir, exist_ok=True)
            for fname in splits[split]:
                shutil.copy(os.path.join(base_path, cls, fname), os.path.join(split_dir, fname))

split_dataset()

# Step 2: Prepare data loaders
img_size = 224
batch_size = 32

transform = {
    'train': transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

data = {
    'train': datasets.ImageFolder('data_split/train', transform=transform['train']),
    'val': datasets.ImageFolder('data_split/val', transform=transform['val']),
    'test': datasets.ImageFolder('data_split/test', transform=transform['test'])
}

data_loader = {
    'train': torch.utils.data.DataLoader(data['train'], batch_size=batch_size, shuffle=True),
    'val': torch.utils.data.DataLoader(data['val'], batch_size=batch_size, shuffle=False),
    'test': torch.utils.data.DataLoader(data['test'], batch_size=1, shuffle=False)
}

# Step 3: Build model using EfficientNetB0
model = models.efficientnet_b0(pretrained=True)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)

# Check for MPS backend availability
device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

# Temporarily switch to CPU for operations to avoid MPS compatibility issues
if device == 'mps':
    device = 'cpu'
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Step 4: Train the model
def train_model(model, criterion, optimizer, data_loader, num_epochs=10):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.train()

    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in data_loader['train']:
            inputs, labels = inputs.to(device), labels.to(device).float()

            # Ensure all tensors are converted to float32 for MPS compatibility
            if device == 'mps':
                inputs = inputs.to(torch.float32)
                labels = labels.to(torch.float32)
                model = model.to(torch.float32)

            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / len(data_loader['train'].dataset)
        epoch_acc = correct / total

        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}')

train_model(model, criterion, optimizer, data_loader, num_epochs=10)

# Step 5: Fine-tune the model (optional but better)
for param in model.features.parameters():
    param.requires_grad = True

optimizer = optim.Adam(model.parameters(), lr=1e-5)
train_model(model, criterion, optimizer, data_loader, num_epochs=5)

# Step 6: Evaluate the model
def evaluate_model(model, data_loader):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()

    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():
        for inputs, labels in data_loader['test']:
            inputs, labels = inputs.to(device), labels.to(device).float()
            outputs = model(inputs).squeeze(dim=1)  # Ensure output shape matches labels
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_loss = running_loss / len(data_loader['test'].dataset)
    test_acc = correct / total

    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}')

evaluate_model(model, data_loader)

# Step 7: Classification report
def classification_report_pytorch(model, data_loader):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in data_loader['test']:
            inputs, labels = inputs.to(device), labels.to(device).float()
            outputs = model(inputs).squeeze()
            preds = (torch.sigmoid(outputs) > 0.5).float()

            y_true.extend(labels.cpu().numpy())
            y_pred.append(preds.item())  # Use .item() to extract scalar value and append

    print(classification_report(y_true, y_pred, target_names=['non_smoker', 'smoker']))

classification_report_pytorch(model, data_loader)

# Step 8: Save the model
torch.save(model.state_dict(), "smoker_classifier.pth")

# Step 9: Predict single image
def predict_image(path):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()

    img = datasets.folder.default_loader(path)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img).squeeze()
        pred = torch.sigmoid(output).item()

    return 'Smoker' if pred > 0.5 else 'Non-Smoker'

# Update the image path for single image classification
print(predict_image("/Users/shivasaivemula/Detection Model/IMG_5495.JPG"))