import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# --- ⚙️ SETTINGS ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 8
epochs = 20  # i3 එක නිසා අපි වට 20ක් ට්‍රේනින් කරමු
img_size = 64  # පින්තූර 64x64 ට කුඩා කරනවා ලැප් එක බේරගන්න

# --- 📸 DATA LOADING ---
# පින්තූර ටික AI එකට තේරෙන විදිහට සකස් කිරීම
transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(root='dataset', transform=transform)
train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)


# --- 🏗️ VISION BRAIN ARCHITECTURE ---
class VisionNet(nn.Module):
    def __init__(self, num_classes):
        super(VisionNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 16 * 16)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


# --- 🚀 TRAINING ---
model = VisionNet(len(dataset.classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"🔥 ECHO Vision Training පටන් ගත්තා (Device: {device})")

for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs} | Loss: {running_loss / len(train_loader):.4f}")

# 💾 මොළය සේව් කිරීම
torch.save(model.state_dict(), 'echo_vision.pth')
print("✅ ECHO Vision මොළය සේව් කළා! (echo_vision.pth)")