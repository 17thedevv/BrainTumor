from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18,
)


class CustomCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, classes),
        )

    def forward(self, images):
        return self.head(self.features(images))


MODELS = ("custom_cnn", "resnet18", "efficientnet_b0")


def build_model(name, classes=4, pretrained=False):
    if name == "custom_cnn":
        return CustomCNN(classes)
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model
    if name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
        return model
    raise ValueError(f"Unknown architecture: {name}")


def trainable_layers(model, name):
    if name == "resnet18":
        return (model.layer4,), model.fc
    if name == "efficientnet_b0":
        return (model.features[-2], model.features[-1]), model.classifier
    return (), model


def training_mode(model, name, fine_tune=True):
    if name == "custom_cnn":
        model.train()
        return
    # Frozen stages keep their ImageNet BatchNorm statistics.
    model.eval()
    backbone, head = trainable_layers(model, name)
    for layer in (*backbone, head) if fine_tune else (head,):
        layer.train()


def cam_layer(model, name):
    if name == "resnet18":
        return model.layer4
    return model.features[-1]
