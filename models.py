import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

class SimpleCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(64*7*7 if in_channels==1 else 64*8*8, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

class SimpleMLP(nn.Module):
    def __init__(self, input_dim=28*28, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

def make_model(name: str, num_classes: int, dataset: str):
    if name.lower() == "mlp":
        input_dim = 28*28 if dataset in ["mnist","fashionmnist"] else 32*32*3
        return SimpleMLP(input_dim=input_dim, num_classes=num_classes)
    if name.lower() == "cnn":
        in_ch = 1 if dataset in ["mnist","fashionmnist"] else 3
        return SimpleCNN(in_channels=in_ch, num_classes=num_classes)
    if name.lower() == "resnet18":
        net = resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    raise ValueError(f"Unknown model {name}")
