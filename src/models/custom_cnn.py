import torch.nn as nn

class CustomCNN(nn.Module):
    def __init__(self, num_classes=11, in_channels=3):
        super().__init__()
        # Feature extraction layers
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),      # Conv layer: input channels -> 32 filters
            nn.BatchNorm2d(32),                            # Batch normalization
            nn.ReLU(inplace=True),                         # Activation
            nn.MaxPool2d(2),                               # Downsample by 2

            nn.Conv2d(32, 64, 3, padding=1),               # Conv layer: 32 -> 64 filters
            nn.BatchNorm2d(64),                            # Batch normalization
            nn.ReLU(inplace=True),                         # Activation
            nn.MaxPool2d(2),                               # Downsample by 2

            nn.Conv2d(64, 128, 3, padding=1),              # Conv layer: 64 -> 128 filters
            nn.BatchNorm2d(128),                           # Batch normalization
            nn.ReLU(inplace=True),                         # Activation
            nn.AdaptiveAvgPool2d((4,4))                    # Output fixed spatial size (4x4)
        )
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),                                  # Flatten feature map
            nn.Linear(128*4*4, 256), nn.ReLU(inplace=True),# Fully connected layer + activation
            nn.Dropout(0.5),                               # Dropout for regularization
            nn.Linear(256, num_classes)                    # Output layer
        )

    def forward(self, x):
        x = self.features(x)       # Pass input through feature extractor
        x = self.classifier(x)     # Pass features through classifier
        return x
