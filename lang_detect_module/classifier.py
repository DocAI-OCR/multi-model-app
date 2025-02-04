import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models

class TextLanguageClassifier(nn.Module):
    def __init__(self):
        super(TextLanguageClassifier, self).__init__()
        # Using a pretrained model like ResNet
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)  # 2 classes: Sinhala, English

    def forward(self, x):
        return self.model(x)