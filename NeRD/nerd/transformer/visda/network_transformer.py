import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.weight_norm as weightNorm
try:
    import timm
except ImportError as e:
    timm = None
    _TIMM_IMPORT_ERROR = e

def calc_coeff(iter_num, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0):
    return np.float32(2.0 * (high - low) / (1.0 + np.exp(-alpha * iter_num / max_iter)) - (high - low) + low)

def init_weights(m):
    classname = m.__class__.__name__
    if 'Conv2d' in classname:
        if getattr(m, 'weight', None) is not None:
            nn.init.kaiming_uniform_(m.weight)
        if getattr(m, 'bias', None) is not None:
            nn.init.zeros_(m.bias)
    elif 'BatchNorm' in classname:
        if getattr(m, 'weight', None) is not None:
            nn.init.normal_(m.weight, 1.0, 0.02)
        if getattr(m, 'bias', None) is not None:
            nn.init.zeros_(m.bias)
    elif 'Linear' in classname:
        if getattr(m, 'weight', None) is not None:
            nn.init.xavier_normal_(m.weight)
        if getattr(m, 'bias', None) is not None:
            nn.init.zeros_(m.bias)

class TransformerBase(nn.Module):

    def __init__(self, model_name='vit_base_patch14_dinov2.lvd142m', pretrained=True, img_size=224):
        super().__init__()
        if timm is None:
            raise ImportError('timm is required. Install it with: pip install timm') from _TIMM_IMPORT_ERROR
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=img_size)
        self.in_features = self.model.num_features
        self.model_name = model_name
        self.img_size = img_size

    def forward(self, x):
        x = self.model(x)
        if x.ndim > 2:
            x = x.mean(dim=tuple(range(2, x.ndim)))
        return x
ViTBase = TransformerBase

class feat_bootleneck(nn.Module):

    def __init__(self, feature_dim, bottleneck_dim=256, type='ori'):
        super().__init__()
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)
        self.bottleneck.apply(init_weights)
        self.type = type

    def forward(self, x):
        x = self.bottleneck(x)
        if self.type == 'bn':
            x = self.bn(x)
        return x

class feat_classifier(nn.Module):

    def __init__(self, class_num, bottleneck_dim=256, type='linear'):
        super().__init__()
        self.type = type
        if type == 'wn':
            self.fc = weightNorm(nn.Linear(bottleneck_dim, class_num), name='weight')
            self.fc.apply(init_weights)
        else:
            self.fc = nn.Linear(bottleneck_dim, class_num)
            self.fc.apply(init_weights)

    def forward(self, x):
        return self.fc(x)
