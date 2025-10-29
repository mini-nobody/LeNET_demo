import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# 设置随机种子，保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

# --------------------------
# 1. 数据准备
# --------------------------
# 数据预处理：转换为Tensor并标准化
transform = transforms.Compose([
    transforms.ToTensor(),  # 转换为[0,1]范围的Tensor
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST数据集的均值和标准差
])

# 加载MNIST数据集
train_dataset = datasets.MNIST(
    root='./data',  # 数据保存路径
    train=True,  # 训练集
    download=True,  # 若本地没有则自动下载
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,  # 测试集
    download=True,
    transform=transform
)

# 数据加载器（批量加载数据）
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# 查看数据集样本
def show_samples(dataset, num_samples=5):
    fig, axes = plt.subplots(1, num_samples, figsize=(10, 2))
    for i in range(num_samples):
        img, label = dataset[i]
        axes[i].imshow(img.squeeze().numpy(), cmap='gray')
        axes[i].set_title(f"Label: {label}")
        axes[i].axis('off')
    plt.show()


# 显示5个训练样本
show_samples(train_dataset)


# --------------------------
# 2. 定义LeNet-5模型
# --------------------------
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # 卷积层：输入1通道（灰度图），输出6通道，卷积核5x5
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)  # MNIST图像为28x28，padding=2保持尺寸
        # 卷积层：输入6通道，输出16通道，卷积核5x5
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        # 全连接层：输入16*5*5（卷积后的特征图尺寸），输出120
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        # 全连接层：输入120，输出84
        self.fc2 = nn.Linear(120, 84)
        # 输出层：10个类别（0-9）
        self.fc3 = nn.Linear(84, 10)
        # 激活函数和池化层
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)  # 平均池化

    def forward(self, x):
        # 输入x形状：[batch_size, 1, 28, 28]
        x = self.pool(self.relu(self.conv1(x)))  # [batch_size, 6, 14, 14]
        x = self.pool(self.relu(self.conv2(x)))  # [batch_size, 16, 5, 5]
        x = x.view(-1, 16 * 5 * 5)  # 展平：[batch_size, 16*5*5=400]
        x = self.relu(self.fc1(x))  # [batch_size, 120]
        x = self.relu(self.fc2(x))  # [batch_size, 84]
        x = self.fc3(x)  # [batch_size, 10]
        return x


# 初始化模型、损失函数和优化器
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LeNet5().to(device)
criterion = nn.CrossEntropyLoss()  # 交叉熵损失（适用于分类问题）
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam优化器


# --------------------------
# 3. 模型训练
# --------------------------
def train(model, train_loader, criterion, optimizer, epochs=10):
    model.train()  # 训练模式
    train_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            # 前向传播
            outputs = model(data)
            loss = criterion(outputs, target)

            # 反向传播和优化
            optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数

            running_loss += loss.item()

            # 打印训练进度
            if (batch_idx + 1) % 100 == 0:
                print(
                    f'Epoch [{epoch + 1}/{epochs}], Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}')

        # 计算每个epoch的平均损失
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f'Epoch [{epoch + 1}/{epochs}], Average Loss: {avg_loss:.4f}\n')

    return train_losses


# 训练模型（可调整epochs参数，这里用5轮示例）
train_losses = train(model, train_loader, criterion, optimizer, epochs=5)

# 绘制训练损失曲线
plt.plot(range(1, len(train_losses) + 1), train_losses)
plt.xlabel('Epoch')
plt.ylabel('Average Loss')
plt.title('Training Loss Curve')
plt.show()


# --------------------------
# 4. 模型测试
# --------------------------
def test(model, test_loader):
    model.eval()  # 测试模式（关闭 dropout/batchnorm等）
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():  # 关闭梯度计算
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)  # 获取预测结果

            total += target.size(0)
            correct += (predicted == target).sum().item()

            # 保存部分预测结果用于可视化
            if len(all_preds) < 10:
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(target.cpu().numpy())

    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')

    # 可视化测试样本的预测结果
    fig, axes = plt.subplots(1, 10, figsize=(15, 3))
    for i in range(10):
        img, true_label = test_dataset[i]
        pred_label = all_preds[i]
        axes[i].imshow(img.squeeze().numpy(), cmap='gray')
        axes[i].set_title(f"True: {true_label}\nPred: {pred_label}")
        axes[i].axis('off')
    plt.tight_layout()
    plt.show()


# 测试模型
test(model, test_loader)

# --------------------------
# 5. 保存模型
# --------------------------
torch.save(model.state_dict(), 'lenet5_mnist.pth')
print("模型已保存为 'lenet5_mnist.pth'")