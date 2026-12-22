import torch.nn as nn
from torchvision import models


class CrackClassifier(nn.Module):

    def __init__(self, num_classes=2):

        super().__init__()

        weights = models.EfficientNet_B0_Weights.DEFAULT

        self.model = models.efficientnet_b0(weights=weights)

        in_features = self.model.classifier[1].in_features

        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)