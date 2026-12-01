import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

batch_size = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.ToTensor()),
    batch_size=batch_size, shuffle=True
)
testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.ToTensor()),
    batch_size=batch_size, shuffle=True
)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(5 * 5 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.clf = nn.Linear(84, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = self.conv2(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = torch.flatten(x, start_dim=1)
        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        x = self.clf(x)
        return x

model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
epochs = 30
accs, losses = [], []

for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, testloss = 0, 0.0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            testloss += F.cross_entropy(out, y).item()
            pred = out.argmax(dim=1)
            correct += pred.eq(y).sum().item()

    acc = correct / len(testloader.dataset)
    testloss /= len(testloader)
    accs.append(acc)
    losses.append(testloss)
    print(f'epoch:{epoch+1:02d}, loss:{testloss:.4f}, acc:{acc:.4f}')

# 绘制训练过程曲线
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(range(1, epochs + 1), losses, marker='o')
axes[0].set_title('Test loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[1].plot(range(1, epochs + 1), accs, marker='o')
axes[1].set_title('Test accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
fig.tight_layout()
plt.savefig('training_curves.png', dpi=160)
plt.show()

# 显示输入图像及前两层特征图
model.eval()
x, y = next(iter(testloader))
x = x.to(device)
with torch.no_grad():
    feature1 = F.avg_pool2d(torch.sigmoid(model.conv1(x)), 2, 2)
    feature2 = F.avg_pool2d(torch.sigmoid(model.conv2(feature1)), 2, 2)

n = 5
imgs = x.detach().cpu().numpy()[:n]
feature_map1 = feature1.detach().cpu().numpy()[:n]
feature_map2 = feature2.detach().cpu().numpy()[:n]
fig, ax = plt.subplots(3, n, figsize=(10, 6))
for i in range(n):
    ax[0, i].imshow(imgs[i].sum(0), cmap='gray')
    ax[0, i].axis('off')
    ax[1, i].imshow(feature_map1[i].sum(0), cmap='gray')
    ax[1, i].axis('off')
    ax[2, i].imshow(feature_map2[i].sum(0), cmap='gray')
    ax[2, i].axis('off')
plt.tight_layout()
plt.savefig('feature_maps.png', dpi=160)
plt.show()
