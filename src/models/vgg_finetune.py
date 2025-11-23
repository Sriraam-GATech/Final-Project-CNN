import torch.nn as nn
from torchvision import models

def vgg16_finetune(num_classes=11, pretrained=True, freeze_features=False):
    """
    Loads a VGG16 model, optionally with pretrained weights, and modifies the classifier
    for fine-tuning on a custom number of classes.

    Args:
        num_classes (int): Number of output classes for classification.
        pretrained (bool): If True, loads pretrained weights on ImageNet.
        freeze_features (bool): If True, freezes the feature extractor parameters.

    Returns:
        vgg (nn.Module): Modified VGG16 model ready for fine-tuning.
    """
    # Load VGG16 model
    vgg = models.vgg16(pretrained=pretrained)
    
    # Optionally freeze feature extractor layers
    if freeze_features:
        for p in vgg.features.parameters():
            p.requires_grad = False
    
    # Replace the last classifier layer to match num_classes
    in_features = vgg.classifier[-1].in_features
    vgg.classifier[-1] = nn.Linear(in_features, num_classes)
    
    return vgg