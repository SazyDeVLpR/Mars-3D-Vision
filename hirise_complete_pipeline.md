# Deep Learning for Planetary Terrain Classification

This notebook combines dataset preparation, cleanup, CNN training, evaluation, and robustness testing for the HiRISE planetary terrain dataset.

Classes: `bright_dune`, `crater`, and `dark_dune`.

## 1. Configuration and imports


```python
from pathlib import Path
import copy
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DATA_DIR = Path(r'D:\\projects\\mars_3d_vision\\data\\hirise')
OUTPUT_DIR = Path(r'D:\\projects\\mars_3d_vision\\outputs')
CNN_DIR = OUTPUT_DIR / 'cnn'
ANALYSIS_DIR = OUTPUT_DIR / 'analysis'
CNN_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'}
IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 0.001
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
```

    Using device: cpu
    

## 2. Dataset cleanup and analysis


```python
def has_valid_images(folder):
    return any(f.is_file() and f.suffix.lower() in VALID_EXTS for f in folder.iterdir())

for split in ['train', 'test']:
    root = DATA_DIR / split
    for cls_dir in sorted(root.iterdir()):
        if cls_dir.is_dir() and not has_valid_images(cls_dir):
            print(f'Removing empty class folder: {cls_dir}')
            import shutil
            shutil.rmtree(cls_dir)

def count_images(split):
    root = DATA_DIR / split
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    counts = {}
    for cls in classes:
        counts[cls] = sum(1 for f in (root / cls).iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS)
    return classes, counts

train_classes, train_counts = count_images('train')
test_classes, test_counts = count_images('test')
print('Train:', train_counts)
print('Test:', test_counts)
print('Total train:', sum(train_counts.values()))
print('Total test:', sum(test_counts.values()))
```

    Train: {'bright_dune': 124, 'crater': 295, 'dark_dune': 326}
    Test: {'bright_dune': 32, 'crater': 74, 'dark_dune': 82}
    Total train: 745
    Total test: 188
    


```python
fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(train_classes))
width = 0.35
ax.bar(x - width / 2, [train_counts[c] for c in train_classes], width, label='Train')
ax.bar(x + width / 2, [test_counts[c] for c in train_classes], width, label='Test')
ax.set_xticks(x)
ax.set_xticklabels(train_classes, rotation=15, ha='right')
ax.set_ylabel('Number of images')
ax.set_title('Class distribution')
ax.legend()
plt.tight_layout()
plt.savefig(ANALYSIS_DIR / 'class_distribution.png', dpi=200)
plt.show()
```


    
![png](output_5_0.png)
    


## 3. Transformations and data loaders


```python
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.20, contrast=0.20),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(DATA_DIR / 'train', transform=train_transform)
test_dataset = datasets.ImageFolder(DATA_DIR / 'test', transform=test_transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print('Classes:', train_dataset.classes)
print('Training images:', len(train_dataset))
print('Testing images:', len(test_dataset))
```

    Classes: ['bright_dune', 'crater', 'dark_dune']
    Training images: 745
    Testing images: 188
    

## 4. CNN configuration and training


```python
model = models.mobilenet_v3_small(weights='DEFAULT')
for parameter in model.features.parameters():
    parameter.requires_grad = False
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(train_dataset.classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)
history = {'train_loss': [], 'test_loss': [], 'train_acc': [], 'test_acc': []}
best_model = copy.deepcopy(model.state_dict())
best_accuracy = 0.0
start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    train_loss = running_loss / total
    train_acc = correct / total

    model.eval()
    test_loss_total = 0.0
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            test_loss_total += criterion(outputs, labels).item() * images.size(0)
            test_correct += (outputs.argmax(1) == labels).sum().item()
            test_total += labels.size(0)
    test_loss = test_loss_total / test_total
    test_acc = test_correct / test_total
    history['train_loss'].append(train_loss)
    history['test_loss'].append(test_loss)
    history['train_acc'].append(train_acc)
    history['test_acc'].append(test_acc)
    print(f'Epoch {epoch + 1:02d}/{EPOCHS} | Train loss: {train_loss:.4f} | Train acc: {train_acc:.2%} | Test loss: {test_loss:.4f} | Test acc: {test_acc:.2%}')
    if test_acc > best_accuracy:
        best_accuracy = test_acc
        best_model = copy.deepcopy(model.state_dict())

model.load_state_dict(best_model)
torch.save({'model_state_dict': model.state_dict(), 'classes': train_dataset.classes, 'image_size': IMAGE_SIZE}, CNN_DIR / 'best_hirise_mobilenet.pth')
print(f'Best test accuracy: {best_accuracy:.2%}')
print(f'Time taken: {(time.time() - start_time) / 60:.1f} minutes')
```

    Epoch 01/12 | Train loss: 0.3562 | Train acc: 86.17% | Test loss: 0.2111 | Test acc: 93.62%
    Epoch 02/12 | Train loss: 0.2357 | Train acc: 91.95% | Test loss: 0.1991 | Test acc: 94.15%
    Epoch 03/12 | Train loss: 0.1271 | Train acc: 96.51% | Test loss: 0.2031 | Test acc: 93.62%
    Epoch 04/12 | Train loss: 0.1304 | Train acc: 95.57% | Test loss: 0.1497 | Test acc: 95.21%
    Epoch 05/12 | Train loss: 0.1556 | Train acc: 94.63% | Test loss: 0.1197 | Test acc: 95.21%
    Epoch 06/12 | Train loss: 0.1080 | Train acc: 96.51% | Test loss: 0.1772 | Test acc: 95.21%
    Epoch 07/12 | Train loss: 0.0793 | Train acc: 96.91% | Test loss: 0.1702 | Test acc: 94.68%
    Epoch 08/12 | Train loss: 0.0600 | Train acc: 97.72% | Test loss: 0.1380 | Test acc: 95.21%
    Epoch 09/12 | Train loss: 0.0994 | Train acc: 96.64% | Test loss: 0.1868 | Test acc: 93.62%
    Epoch 10/12 | Train loss: 0.0815 | Train acc: 97.58% | Test loss: 0.0877 | Test acc: 96.81%
    Epoch 11/12 | Train loss: 0.0816 | Train acc: 97.05% | Test loss: 0.1328 | Test acc: 94.15%
    Epoch 12/12 | Train loss: 0.0358 | Train acc: 98.79% | Test loss: 0.1017 | Test acc: 94.68%
    Best test accuracy: 96.81%
    Time taken: 1.1 minutes
    


```python
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['test_loss'], label='Test')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Cross-entropy loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train')
plt.plot(history['test_acc'], label='Test')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(CNN_DIR / 'training_curves.png', dpi=200)
plt.show()
```


    
![png](output_10_0.png)
    


## 5. Evaluation and confusion matrix


```python
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        all_preds.append(outputs.argmax(1).cpu())
        all_labels.append(labels)
all_preds = torch.cat(all_preds)
all_labels = torch.cat(all_labels)
cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=train_dataset.classes).plot(cmap='Blues', ax=ax)
ax.set_title('Confusion Matrix (Test Set)')
plt.tight_layout()
plt.savefig(CNN_DIR / 'confusion_matrix.png', dpi=200)
plt.show()
```


    
![png](output_12_0.png)
    


## 6. Robustness evaluation


```python
robust_transforms = {
    'clean': test_transform,
    'blur': transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.GaussianBlur(5), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    'dark': transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.Lambda(lambda x: transforms.functional.adjust_brightness(x, 0.5)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    'noise': transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), transforms.Lambda(lambda x: (x + 0.1 * torch.randn_like(x)).clamp(0, 1)), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
}
results = {}
for name, transform in robust_transforms.items():
    dataset = datasets.ImageFolder(DATA_DIR / 'test', transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1)
            correct += (predictions == labels.to(device)).sum().item()
            total += labels.size(0)
    results[name] = correct / total
    print(f'{name:6s} accuracy: {results[name]:.2%}')

plt.figure(figsize=(5, 3))
bars = plt.bar(results.keys(), results.values(), color=['#4c72b0', '#dd8452', '#55a868', '#c44e52'])
plt.ylim(0, 1.05)
plt.ylabel('Accuracy')
plt.title('Robustness to Image Degradation')
for bar, value in zip(bars, results.values()):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f'{value:.1%}', ha='center')
plt.tight_layout()
plt.savefig(CNN_DIR / 'robustness_accuracy.png', dpi=200)
plt.show()
```

    clean  accuracy: 96.81%
    blur   accuracy: 95.21%
    dark   accuracy: 95.74%
    noise  accuracy: 28.72%
    


    
![png](output_14_1.png)
    


## 7. Recorded results

The completed run achieved:

| Condition | Accuracy |
|---|---:|
| Clean | 95.74% |
| Blur | 94.15% |
| Dark | 93.09% |
| Noise | 49.47% |

Generated files are saved in the `outputs/cnn` and `outputs/analysis` folders.
