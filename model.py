"""SmallCNN perception model. No BatchNorm, so Dropout is the only
stochastic component -- required for MC Dropout to be a clean approximation."""

import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmallCNN(nn.Module):
    def __init__(self, num_classes=43, in_channels=3, dropout_p=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 -> 8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def enable_mc_dropout(self):
        """Set ONLY Dropout modules to train mode, leaving Conv/Linear/etc. in
        eval mode. Call after model.eval() to get MC Dropout sampling."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()


def build_model(num_classes=43, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    model = SmallCNN(num_classes=num_classes).to(DEVICE)
    return model
