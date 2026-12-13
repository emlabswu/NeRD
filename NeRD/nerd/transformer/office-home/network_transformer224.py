import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.weight_norm as weightNorm
try:
    import timm
except ImportError as e:
    timm = None
    _TIMM_IMPORT_ERROR = e
try:
    from safetensors.torch import load_file
except ImportError as e:
    load_file = None
    _SAFETENSORS_IMPORT_ERROR = e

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

def _resize_pos_embed_for_model(state_dict, model):
    if 'pos_embed' not in state_dict or not hasattr(model, 'pos_embed'):
        return state_dict
    src = state_dict['pos_embed']
    dst = model.pos_embed
    if tuple(src.shape) == tuple(dst.shape):
        return state_dict
    num_prefix_tokens = int(getattr(model, 'num_prefix_tokens', 1))
    src_patch_tokens = src.shape[1] - num_prefix_tokens
    dst_patch_tokens = dst.shape[1] - num_prefix_tokens
    src_size = int(round(math.sqrt(src_patch_tokens)))
    dst_size = int(round(math.sqrt(dst_patch_tokens)))
    if src_size * src_size != src_patch_tokens:
        raise RuntimeError(f'Cannot resize checkpoint pos_embed: {src_patch_tokens} patch tokens is not a square grid.')
    if dst_size * dst_size != dst_patch_tokens:
        raise RuntimeError(f'Cannot resize model pos_embed: {dst_patch_tokens} patch tokens is not a square grid.')
    prefix = src[:, :num_prefix_tokens]
    patch = src[:, num_prefix_tokens:]
    original_dtype = patch.dtype
    patch = patch.float().reshape(1, src_size, src_size, src.shape[-1]).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, size=(dst_size, dst_size), mode='bicubic', align_corners=False)
    patch = patch.permute(0, 2, 3, 1).reshape(1, dst_size * dst_size, src.shape[-1]).to(dtype=original_dtype)
    state_dict['pos_embed'] = torch.cat([prefix, patch], dim=1)
    print('Resized pos_embed: {} -> {}'.format(tuple(src.shape), tuple(state_dict['pos_embed'].shape)))
    return state_dict

def _load_local_pretrained(model, pretrained_path):
    if pretrained_path is None:
        raise ValueError('pretrained=True but pretrained_path is None.')
    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError('Cannot find local DINOv2 checkpoint: ' + pretrained_path)
    if load_file is None:
        raise ImportError('safetensors is required. Install it with: pip install safetensors') from _SAFETENSORS_IMPORT_ERROR
    print('Loading local DINOv2 pretrained weights:')
    state_dict = load_file(pretrained_path, device='cpu')
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith('module.'):
            new_key = new_key[len('module.'):]
        if new_key.startswith('model.'):
            new_key = new_key[len('model.'):]
        cleaned[new_key] = value
    cleaned = _resize_pos_embed_for_model(cleaned, model)
    msg = model.load_state_dict(cleaned, strict=False)
    print('Missing keys:', msg.missing_keys)
    print('Unexpected keys:', msg.unexpected_keys)
    if msg.missing_keys or msg.unexpected_keys:
        raise RuntimeError('Local DINOv2 checkpoint does not match the requested backbone.')
    print('Local DINOv2 weights loaded successfully.')

class TransformerBase(nn.Module):

    def __init__(self, model_name='vit_base_patch14_dinov2.lvd142m', pretrained=True, pretrained_path=None, img_size=224):
        super().__init__()
        if timm is None:
            raise ImportError('timm is required. Install it with: pip install timm') from _TIMM_IMPORT_ERROR
        self.model = timm.create_model(model_name, pretrained=False, num_classes=0, img_size=img_size)
        self.in_features = self.model.num_features
        self.model_name = model_name
        self.img_size = img_size
        if pretrained:
            _load_local_pretrained(self.model, pretrained_path)

    def forward(self, x):
        x = self.model(x)
        if x.ndim > 2:
            x = x.mean(dim=tuple(range(2, x.ndim)))
        return x
ViTBase = TransformerBase

class feat_bootleneck(nn.Module):

    def __init__(self, feature_dim, bottleneck_dim=256, type='ori'):
        super().__init__()
        self.type = type
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)
        self.bottleneck.apply(init_weights)
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)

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
        elif type == 'linear':
            self.fc = nn.Linear(bottleneck_dim, class_num)
        else:
            raise ValueError('Unknown classifier type: ' + str(type))
        self.fc.apply(init_weights)

    def forward(self, x):
        return self.fc(x)
