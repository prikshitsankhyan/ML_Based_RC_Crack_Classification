import torch

from src.model import CrackClassifier

model = CrackClassifier()

print(model)

dummy = torch.randn(1, 3, 224, 224)

output = model(dummy)

print("\nOutput Shape:", output.shape)