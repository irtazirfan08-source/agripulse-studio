import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionFeatureExtractor(nn.Module):
    """Convolutional backbone extracting spatial diagnostic features with Grad-CAM hooks."""
    def __init__(self, output_dim=128):
        super(VisionFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Target layer for Grad-CAM visual explainability
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, output_dim)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Final conv feature maps for attention mapping
        x = F.relu(self.bn4(self.conv4(x)))
        self.last_conv_feature_map = x  # Cache for Grad-CAM
        
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc(x))
        return x


class TabularMLP(nn.Module):
    """Dense network processing continuous environmental and symptom metrics."""
    def __init__(self, input_dim=4, output_dim=64):
        super(TabularMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class AgriPulseMultimodalNet(nn.Module):
    """
    Multimodal Diagnostic Network fusing visual representations
    and tabular environmental telemetry.
    """
    def __init__(self, num_classes=4, tabular_dim=4):
        super(AgriPulseMultimodalNet, self).__init__()
        self.vision_extractor = VisionFeatureExtractor(output_dim=128)
        self.tabular_mlp = TabularMLP(input_dim=tabular_dim, output_dim=64)
        
        # Fusion layer: 128 (Vision) + 64 (Tabular) = 192 features
        self.fusion_fc = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, vision_input, tabular_input):
        v_feat = self.vision_extractor(vision_input)
        t_feat = self.tabular_mlp(tabular_input)
        
        # Multimodal fusion
        fused = torch.cat((v_feat, t_feat), dim=1)
        logits = self.fusion_fc(fused)
        return logits