"""Conventional, randomly initialized ResNet18 for twelve-lead ECG."""
from torch import nn


class BasicBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                                       nn.BatchNorm1d(out_channels))
                         if stride != 1 or in_channels != out_channels else nn.Identity())

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(h)) + self.shortcut(x))


class ResNet1D18(nn.Module):
    def __init__(self, nOUT, base_dim=64):
        super().__init__()
        if type(base_dim) is not int or base_dim <= 0:
            raise ValueError("base_dim must be a positive integer")
        self.stem = nn.Sequential(nn.Conv1d(12, base_dim, 7, 2, 3, bias=False),
                                  nn.BatchNorm1d(base_dim), nn.ReLU(inplace=True),
                                  nn.MaxPool1d(3, 2, 1))
        stages, channels = [], base_dim
        for i, width in enumerate((base_dim, base_dim * 2, base_dim * 4, base_dim * 8)):
            stages.append(nn.Sequential(BasicBlock1D(channels, width, 1 if i == 0 else 2),
                                        BasicBlock1D(width, width)))
            channels = width
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(channels, nOUT)

    def forward(self, x):
        if x.ndim == 4 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.ndim != 3 or x.shape[1] != 12 or x.shape[2] < 1:
            raise ValueError("input must have shape [B,12,L] or [B,1,12,L] with L>=1")
        return self.classifier(self.pool(self.stages(self.stem(x))).flatten(1))
