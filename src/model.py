import torch
import torch.nn as nn
from torchvision import models

def build_model(
    model_name: str = "resnet50",
    num_classes: int = 7,
    pretrained: bool = True
) -> nn.Module:
    """
    Backbone factory supporting 'resnet50' (primary default), 'resnet18', and 'mobilenet_v3_small'.
    Replaces the classification head to output raw pre-softmax logits z in R^(B x num_classes).
    """
    model_name_lower = model_name.lower()
    
    if model_name_lower == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        
    elif model_name_lower == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        
    elif model_name_lower == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        
    else:
        raise ValueError(
            f"Unsupported model_name: '{model_name}'. Choose from ['resnet50', 'resnet18', 'mobilenet_v3_small']."
        )
        
    return model

