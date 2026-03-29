import torch
import torch.nn as nn
import timm


class TrafficModelFactory(nn.Module):
    def __init__(self, model_name='resnet50', pretrained=True, num_user_classes=13):
        super().__init__()
        self.model_name = model_name
        
        # Load the backbone (CNNs & Transformers)
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='')

        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Dynamic feature detection (Fix the RuntimeError)
        self.num_features = self._get_actual_feat_dim()
        print(f"Detected feature dim for {model_name}: {self.num_features}")

        # Dedicated Heads for Multi-Task Learning
        self.user_head = nn.Linear(self.num_features, num_user_classes)
        self.weather_head = nn.Linear(self.num_features, 4)  # Sunny, Rainy, etc.
        self.anomaly_head = nn.Linear(self.num_features, 2)  # Normal vs Anomaly

    def _get_actual_feat_dim(self):
        """Calculates the exact feature dimension after pooling."""
        self.backbone.eval()
        
        with torch.no_grad():
            # Create a tiny dummy image
            dummy_input = torch.randn(1, 3, 224, 224)
            dummy_out = self.backbone(dummy_input)
            
            # If it's a CNN [B, C, H, W], apply pooling and flatten
            if len(dummy_out.shape) == 4:
                dummy_out = self.pool(dummy_out)
                dim = dummy_out.shape[1]
            # If it's a Transformer [B, Seq, Dim], take the first token
            else:
                dim = dummy_out.shape[2]
        return dim

    def forward(self, x):
        features = self.backbone(x)
        
        # Handle CNN vs Transformer output shapes
        if len(features.shape) == 4: # CNN [B, C, H, W]
            features = self.pool(features).view(features.size(0), -1)
        else: # Transformer [B, Seq, Dim]
            features = features[:, 0] # Extract CLS token

        return self.user_head(features), self.weather_head(features), self.anomaly_head(features)
