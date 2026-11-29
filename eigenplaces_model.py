"""Local EigenPlaces ResNet-50 + GeM definition shared by lifelong tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import torchvision
    import torchvision.transforms as tvf
    import torchvision.transforms.functional as TF
except ImportError:   # Jetson: torchvision ships stub modules, no C++ extensions
    torchvision = tvf = TF = None


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))
        ).pow(1.0 / self.p)


class L2(nn.Module):
    def forward(self, x):
        return F.normalize(x, p=2, dim=1)


# Standalone ResNet50 backbone builder — avoids torchvision.models which is a stub on Jetson
def _resnet50_backbone():
    class Bottleneck(nn.Module):
        expansion = 4
        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(planes * 4)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
        def forward(self, x):
            i = x
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
            x = self.bn3(self.conv3(x))
            if self.downsample is not None:
                i = self.downsample(i)
            return self.relu(x + i)

    class ResNet50(nn.Module):
        def __init__(self):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = self._make_layer(64, 3, stride=1)
            self.layer2 = self._make_layer(128, 4, stride=2)
            self.layer3 = self._make_layer(256, 6, stride=2)
            self.layer4 = self._make_layer(512, 3, stride=2)
        def _make_layer(self, planes, blocks, stride):
            downsample = None
            if stride != 1 or self.inplanes != planes * 4:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * 4, 1, stride, bias=False),
                    nn.BatchNorm2d(planes * 4))
            layers = [Bottleneck(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * 4
            for _ in range(1, blocks):
                layers.append(Bottleneck(self.inplanes, planes))
            return nn.Sequential(*layers)
        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            return x
    return ResNet50()


class EigenPlaces(nn.Module):
    def __init__(self):
        super().__init__()
        # Use standalone ResNet50 builder (Jetson torchvision is a stub missing models)
        if torchvision is not None and hasattr(torchvision, 'models'):
            rn = torchvision.models.resnet50(weights=None)
        else:
            rn = _resnet50_backbone()
        self.backbone = nn.Sequential(*list(rn.children())[:8])
        self.aggregation = nn.Sequential(
            L2(), GeM(), nn.Flatten(), nn.Linear(2048, 2048), L2())

    def forward(self, x):
        return self.aggregation(self.backbone(x))


def load_model(weights_path: str, device: str):
    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"EigenPlaces weights not found: {path}; set EIGENPLACES_TORCH_WEIGHTS")
    model = EigenPlaces().eval().to(device)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state, strict=False)
    return model


_BASE_TF = None if tvf is None else tvf.Compose([
    tvf.ToTensor(),
    tvf.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def describe_rgb(model, rgb: np.ndarray, device: str) -> np.ndarray:
    if _BASE_TF is None:
        tensor = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().div_(255.)
        mean = torch.tensor([.485, .456, .406], dtype=tensor.dtype)[:, None, None]
        std = torch.tensor([.229, .224, .225], dtype=tensor.dtype)[:, None, None]
        tensor = F.interpolate(((tensor-mean)/std)[None], (322, 322),
                               mode="bilinear", align_corners=False, antialias=True)
    else:
        tensor = TF.resize(_BASE_TF(Image.fromarray(rgb)), (322, 322), antialias=True)[None]
    with torch.no_grad():
        desc = model(tensor.to(device)).squeeze(0).cpu().numpy()
    return desc / (np.linalg.norm(desc) + 1e-9)
