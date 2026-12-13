import argparse
import os
import os.path as osp
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from utils import *
import network
try:
    import clip
except Exception:
    clip = None

class ImageList_idx(Dataset):

    def __init__(self, image_list, labels=None, transform=None, target_transform=None, mode='RGB'):
        imgs = make_dataset(image_list, labels)
        self.imgs = imgs
        self.transform = transform
        self.target_transform = target_transform
        if mode == 'RGB':
            self.loader = rgb_loader
        elif mode == 'L':
            self.loader = l_loader
        else:
            raise ValueError('Unsupported image mode: ' + str(mode))

    def __getitem__(self, index):
        path, target = self.imgs[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return (img, target, index)

    def __len__(self):
        return len(self.imgs)
OFFICE_HOME_DOMAIN = {'a': 'Art', 'c': 'Clipart', 'p': 'Product', 'r': 'Real_World'}

def office_load_idx(args):
    if '2' not in args.dset:
        raise ValueError('Office-Home task must look like a2c/a2p/.../r2p, got: ' + args.dset)
    ss, tt = args.dset.lower().split('2', 1)
    if ss not in OFFICE_HOME_DOMAIN or tt not in OFFICE_HOME_DOMAIN or ss == tt:
        raise ValueError('Invalid Office-Home task: ' + args.dset)
    source_name = OFFICE_HOME_DOMAIN[ss]
    target_name = OFFICE_HOME_DOMAIN[tt]
    args.s_dset_path = osp.join(args.data_dir, source_name + '.txt')
    args.t_dset_path = osp.join(args.data_dir, target_name + '.txt')
    args.test_dset_path = args.t_dset_path
    for path in (args.s_dset_path, args.t_dset_path):
        if not osp.isfile(path):
            raise FileNotFoundError('Cannot find Office-Home list: ' + path)
    s_lines = open(args.s_dset_path).readlines()
    t_lines = open(args.t_dset_path).readlines()
    target_train = ImageList_idx(t_lines, transform=image_target())
    target_test = ImageList_idx(t_lines, transform=image_test())
    prototype_set = ImageList_idx(t_lines, transform=image_test())
    target_loader = DataLoader(target_train, batch_size=args.batch_size, shuffle=True, num_workers=args.worker, drop_last=False)
    test_loader = DataLoader(target_test, batch_size=args.batch_size * 3, shuffle=False, num_workers=args.worker, drop_last=False)
    prototype_loader = DataLoader(prototype_set, batch_size=args.batch_size * 3, shuffle=False, num_workers=args.worker, drop_last=False)
    return {'target': target_loader, 'test': test_loader, 'prototype': prototype_loader}

def _norm_name(s):
    return s.lower().replace('-', ' ').replace('_', ' ').replace('/', ' ').replace('\\', ' ').replace('  ', ' ').strip()

def _infer_label_names_from_loader(loader, class_num):
    ds = loader.dataset
    items = getattr(ds, 'imgs', None) or getattr(ds, 'samples', None)
    if items is None:
        raise RuntimeError('Dataset has no imgs/samples field; cannot align Office-Home class order.')
    label2name = [''] * class_num
    filled = set()
    for path, y in items:
        y = int(y)
        if y not in filled:
            label2name[y] = osp.basename(osp.dirname(path))
            filled.add(y)
            if len(filled) == class_num:
                break
    if any((n == '' for n in label2name)):
        raise RuntimeError('Could not infer all Office-Home class names from target paths.')
    return label2name

def _build_perm(dataset_label_names, classnames_from_file):
    name2idx = {_norm_name(n): i for i, n in enumerate(classnames_from_file)}
    aliases = {'postit notes': 'postit notes', 'flip flops': 'flipflops', 'ringbinder': 'ring binder', 'paperclip': 'paper clip', 'desk lamp': 'desk lamp'}
    perm = []
    missing = []
    for n in dataset_label_names:
        k = _norm_name(n)
        if k not in name2idx:
            k2 = aliases.get(k, k)
            if k2 not in name2idx:
                missing.append(n)
                continue
            k = k2
        perm.append(name2idx[k])
    if missing:
        raise ValueError('Office-Home class names not found in classname file: ' + str(missing[:10]))
    return torch.tensor(perm, dtype=torch.long)

def _get_target_paths_from_loader(loader):
    ds = loader.dataset
    items = getattr(ds, 'imgs', None) or getattr(ds, 'samples', None)
    if items is None:
        raise RuntimeError('Dataset has no imgs/samples field; cannot get CLIP target paths.')
    return [p for p, _ in items]

@torch.no_grad()
def cal_acc(loader, netF, netC):
    netF.eval()
    netC.eval()
    all_output = []
    all_label = []
    for inputs, labels, _ in loader:
        inputs = inputs.cuda(non_blocking=True)
        features = netF(inputs)
        outputs = netC(features)
        all_output.append(outputs.float().cpu())
        all_label.append(labels.long().cpu())
    all_output = torch.cat(all_output, dim=0)
    all_label = torch.cat(all_label, dim=0)
    predict = all_output.argmax(dim=1)
    matrix = confusion_matrix(all_label.numpy(), predict.numpy(), labels=list(range(args.class_num)))
    denominator = matrix.sum(axis=1)
    acc = np.divide(matrix.diagonal(), denominator, out=np.zeros(args.class_num, dtype=np.float64), where=denominator != 0) * 100.0
    mean_acc = float(acc.mean())
    overall_acc = float((predict == all_label).float().mean().item() * 100.0)
    acc_str = ' '.join((str(np.round(x, 2)) for x in acc))
    return (mean_acc, overall_acc, acc_str)

def op_copy(optimizer):
    for param_group in optimizer.param_groups:
        param_group['lr0'] = param_group['lr']
    return optimizer

def lr_scheduler(optimizer, iter_num, max_iter, gamma=10, power=0.75):
    decay = (1 + gamma * iter_num / max_iter) ** (-power)
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['lr0'] * decay
        param_group['weight_decay'] = 0.001
        param_group['momentum'] = 0.9
        param_group['nesterov'] = True
    return optimizer
VISDA12_CLASSES = ['plane', 'bike', 'bus', 'car', 'horse', 'knife', 'motorcycle', 'person', 'plant', 'skateboard', 'train', 'truck']

def get_clip_classnames(args):
    if not args.clip_classnames:
        raise ValueError('Office-Home requires --clip_classnames.')
    if not osp.isfile(args.clip_classnames):
        raise FileNotFoundError(args.clip_classnames)
    with open(args.clip_classnames, 'r', encoding='utf-8', errors='ignore') as f:
        names = [x.strip() for x in f if x.strip() and (not x.lstrip().startswith('#'))]
    if names and names[0].startswith('\ufeff'):
        names[0] = names[0].lstrip('\ufeff')
    if len(names) != args.class_num:
        raise ValueError('classnames={} but class_num={}'.format(len(names), args.class_num))
    return names

@torch.no_grad()
def precompute_clip_labels(args, target_loader, num_sample):
    if clip is None:
        raise ImportError('OpenAI CLIP is not installed.')
    device = torch.device('cuda')
    if args.clip_model_path:
        if not osp.isfile(args.clip_model_path):
            raise FileNotFoundError('Cannot find CLIP checkpoint:\n' + args.clip_model_path)
        clip_source = args.clip_model_path
    else:
        clip_source = args.clip_backbone
    print('\n' + '=' * 70)
    print('[CLIP] backbone:', args.clip_backbone)
    clip_model, clip_preprocess = clip.load(clip_source, device=device, jit=False)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False
    classnames = get_clip_classnames(args)
    texts = ['a photo of a {}.'.format(name.replace('_', ' ')) for name in classnames]
    text_tokens = clip.tokenize(texts).to(device)
    text_features = clip_model.encode_text(text_tokens).float()
    text_features = F.normalize(text_features, dim=-1)
    dataset_label_names = _infer_label_names_from_loader(target_loader, args.class_num)
    perm = _build_perm(dataset_label_names, classnames).to(device)
    text_features = text_features[perm]
    image_paths = _get_target_paths_from_loader(target_loader)
    if len(image_paths) != num_sample:
        raise RuntimeError('CLIP target count {} != dataset count {}'.format(len(image_paths), num_sample))
    pseudo_labels = torch.empty(num_sample, dtype=torch.long)
    pseudo_conf = torch.empty(num_sample, dtype=torch.float32)
    clip_logit_bank = torch.empty(num_sample, args.class_num, dtype=torch.float32)
    for start in tqdm(range(0, num_sample, args.clip_batch_size), desc='CLIP {} pseudo labels + raw p'.format(args.clip_backbone)):
        end = min(start + args.clip_batch_size, num_sample)
        images = [clip_preprocess(Image.open(path).convert('RGB')) for path in image_paths[start:end]]
        images = torch.stack(images).to(device, non_blocking=True)
        image_features = clip_model.encode_image(images).float()
        image_features = F.normalize(image_features, dim=-1)
        logits = clip_model.logit_scale.exp().float() * image_features @ text_features.t()
        clip_logit_bank[start:end] = logits.detach().float().cpu()
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        pseudo_labels[start:end] = pred.cpu()
        pseudo_conf[start:end] = conf.cpu()
    counts = torch.bincount(pseudo_labels, minlength=args.class_num)
    print('[CLIP] pseudo-label counts:', counts.tolist())
    print('[CLIP] mean confidence: {:.4f}'.format(pseudo_conf.mean().item()))
    high_conf_num = int((pseudo_conf >= 0.8).sum().item())
    print('[CLIP-neighbor] pre-softmax p bank: shape={} | threshold={:.3f}'.format(tuple(clip_logit_bank.shape), args.clip_neighbor_threshold))
    print('=' * 70 + '\n')
    del clip_model
    del text_features
    torch.cuda.empty_cache()
    return (pseudo_labels, pseudo_conf, clip_logit_bank)

@torch.no_grad()
def update_clip_prototype_statistics(loader, netF, clip_label_bank, clip_conf_bank, class_num, bottleneck_dim, cov_reg=0.001):
    netF.eval()
    num_sample = len(loader.dataset)
    feature_bank = torch.empty(num_sample, bottleneck_dim, dtype=torch.float32)
    for inputs, _, indices in tqdm(loader, desc='Refresh CLIP class prototypes', leave=False):
        inputs = inputs.cuda(non_blocking=True)
        features = netF(inputs)
        features = F.normalize(features, dim=1)
        feature_bank[indices.long()] = features.detach().cpu()
    label_bank = clip_label_bank.long().cpu()
    conf_bank = clip_conf_bank.float().cpu()
    prototypes = torch.zeros(class_num, bottleneck_dim, dtype=torch.float32)
    diag_vars = torch.ones(class_num, bottleneck_dim, dtype=torch.float32)
    class_counts = []
    global_mean = feature_bank.mean(dim=0)
    global_mean = F.normalize(global_mean.unsqueeze(0), dim=1).squeeze(0)
    global_var = (feature_bank - global_mean).pow(2).mean(dim=0).clamp_min(cov_reg)
    for c in range(class_num):
        idx = torch.where(label_bank == c)[0]
        class_counts.append(int(idx.numel()))
        if idx.numel() == 0:
            prototypes[c] = global_mean
            diag_vars[c] = global_var
            continue
        z = feature_bank[idx]
        w = conf_bank[idx].clamp_min(1e-06)
        w = w / w.sum()
        mu = (z * w.unsqueeze(1)).sum(dim=0)
        mu = F.normalize(mu.unsqueeze(0), dim=1).squeeze(0)
        prototypes[c] = mu
        if idx.numel() >= 2:
            residual = z - mu.unsqueeze(0)
            var = (residual.pow(2) * w.unsqueeze(1)).sum(dim=0)
            diag_vars[c] = var.clamp_min(cov_reg)
        else:
            diag_vars[c] = global_var
    print('[Prototype] class counts:', class_counts)
    print('[Prototype] mean diagonal variance: {:.6f}'.format(diag_vars.mean().item()))
    return (prototypes.cuda(non_blocking=True), diag_vars.cuda(non_blocking=True), feature_bank)

def prototype_mahalanobis_loss(features, clip_labels, prototypes, diag_vars):
    z = F.normalize(features, dim=1)
    mu = prototypes[clip_labels]
    var = diag_vars[clip_labels]
    dist = ((z - mu).pow(2) / var).mean(dim=1)
    return dist.mean()

@torch.no_grad()
def build_clip_p_neighbor_bank(clip_logit_bank, threshold=0.8, real_positive_k=4, query_chunk=512):
    if clip_logit_bank.ndim != 2:
        raise ValueError('clip_logit_bank must be [N,C], got {}'.format(tuple(clip_logit_bank.shape)))
    clip_p_norm_bank = F.normalize(clip_logit_bank.float(), dim=1).cpu()
    N = clip_p_norm_bank.size(0)
    if N <= 1:
        raise RuntimeError('Need at least 2 target samples to build CLIP neighbors.')
    k_eff = min(real_positive_k, N - 1)
    positive_index_bank = torch.arange(N).view(-1, 1).repeat(1, real_positive_k)
    positive_valid_bank = torch.zeros(N, real_positive_k, dtype=torch.bool)
    perturb_source_bank = torch.arange(N, dtype=torch.long)
    positive_count_bank = torch.zeros(N, dtype=torch.long)
    device = torch.device('cuda')
    p_all = clip_p_norm_bank.to(device, non_blocking=True)
    for st in tqdm(range(0, N, query_chunk), desc='Build CLIP-p threshold neighbors', leave=False):
        ed = min(st + query_chunk, N)
        query = p_all[st:ed]
        sim = query @ p_all.t()
        row = torch.arange(ed - st, device=device)
        self_col = torch.arange(st, ed, device=device)
        sim[row, self_col] = -float('inf')
        all_positive = sim > threshold
        positive_count_bank[st:ed] = all_positive.sum(dim=1).cpu()
        if k_eff > 0:
            top_val, top_idx = torch.topk(sim, k=k_eff, dim=1, largest=True)
            valid = top_val > threshold
            safe_idx = top_idx.clone()
            self_expand = self_col.view(-1, 1).expand_as(safe_idx)
            safe_idx[~valid] = self_expand[~valid]
            positive_index_bank[st:ed, :k_eff] = safe_idx.cpu()
            positive_valid_bank[st:ed, :k_eff] = valid.cpu()
            has_positive = valid.any(dim=1)
            best_idx = top_idx[:, 0]
            perturb = self_col.clone()
            perturb[has_positive] = best_idx[has_positive]
            perturb_source_bank[st:ed] = perturb.cpu()
    count_np = positive_count_bank.numpy()
    print('[CLIP-p Neighbor] threshold={:.3f}'.format(threshold))
    print('[CLIP-p Neighbor] positive count per anchor: mean={:.2f} | median={:.1f} | min={} | max={}'.format(float(count_np.mean()), float(np.median(count_np)), int(count_np.min()), int(count_np.max())))
    zero_count = int((positive_count_bank == 0).sum().item())
    print('[CLIP-p Neighbor] anchors with no positive: {}/{} ({:.2f}%)'.format(zero_count, N, 100.0 * zero_count / max(N, 1)))
    print('[CLIP-p Neighbor] at most {} real positives are used in L_con; all remaining non-self samples with similarity <= threshold belong to the negative pool.'.format(real_positive_k))
    del p_all
    torch.cuda.empty_cache()
    return (positive_index_bank, positive_valid_bank, perturb_source_bank, positive_count_bank, clip_p_norm_bank)

@torch.no_grad()
def build_perturbed_positive_clip_p(anchor_features, base_positive_features, has_positive, noise_scale=0.1):
    anchor_detached = F.normalize(anchor_features.detach(), dim=1)
    base = F.normalize(base_positive_features.detach(), dim=1)
    direction = base - anchor_detached
    local_radius = direction.norm(dim=1, keepdim=True).clamp_min(0.001)
    noise = torch.randn_like(base)
    noise = noise / noise.norm(dim=1, keepdim=True).clamp_min(1e-06)
    noise = noise * noise_scale * local_radius
    z_aug = F.normalize(base + noise, dim=1)
    return z_aug

@torch.no_grad()
def sample_clip_p_hard_negative_features(anchor_features, tar_idx, feature_bank_gpu, clip_p_norm_bank_gpu, threshold=0.8, negative_k=5):
    device = anchor_features.device
    tar_idx_gpu = tar_idx.long().to(device, non_blocking=True)
    anchor = F.normalize(anchor_features, dim=1)
    p_anchor = clip_p_norm_bank_gpu[tar_idx_gpu]
    clip_sim = p_anchor @ clip_p_norm_bank_gpu.t()
    negative_mask = clip_sim <= threshold
    rows = torch.arange(anchor.size(0), device=device)
    negative_mask[rows, tar_idx_gpu] = False
    target_sim = anchor @ feature_bank_gpu.t()
    masked_target_sim = target_sim.masked_fill(~negative_mask, -float('inf'))
    k_eff = min(negative_k, max(feature_bank_gpu.size(0) - 1, 1))
    hard_val, hard_idx = torch.topk(masked_target_sim, k=k_eff, dim=1, largest=True)
    hard_valid = torch.isfinite(hard_val)
    negative_features = feature_bank_gpu[hard_idx].detach()
    if k_eff < negative_k:
        pad_num = negative_k - k_eff
        pad_feat = negative_features[:, -1:, :].expand(-1, pad_num, -1)
        pad_valid = hard_valid[:, -1:].expand(-1, pad_num)
        negative_features = torch.cat([negative_features, pad_feat], dim=1)
        hard_valid = torch.cat([hard_valid, pad_valid], dim=1)
    return (negative_features, hard_valid)

def neighborhood_contrastive_loss(features, tar_idx, feature_bank_gpu, clip_p_norm_bank_gpu, positive_index_bank, positive_valid_bank, perturb_source_bank, threshold=0.8, temperature=0.07, negative_k=5, perturb_noise=0.1):
    device = features.device
    anchor = F.normalize(features, dim=1)
    tar_idx_cpu = tar_idx.long().cpu()
    pos_indices = positive_index_bank[tar_idx_cpu].to(device, non_blocking=True)
    pos_valid = positive_valid_bank[tar_idx_cpu].to(device, non_blocking=True)
    perturb_indices = perturb_source_bank[tar_idx_cpu].to(device, non_blocking=True)
    real_positive_features = feature_bank_gpu[pos_indices].detach()
    real_positive_features = F.normalize(real_positive_features, dim=2)
    base_positive_features = feature_bank_gpu[perturb_indices].detach()
    has_positive = pos_valid.any(dim=1)
    z_aug = build_perturbed_positive_clip_p(anchor_features=anchor, base_positive_features=base_positive_features, has_positive=has_positive, noise_scale=perturb_noise)
    negative_features, negative_valid = sample_clip_p_hard_negative_features(anchor_features=anchor, tar_idx=tar_idx, feature_bank_gpu=feature_bank_gpu, clip_p_norm_bank_gpu=clip_p_norm_bank_gpu, threshold=threshold, negative_k=negative_k)
    negative_features = F.normalize(negative_features, dim=2)
    pos_sim_raw = (anchor.unsqueeze(1) * real_positive_features).sum(dim=2)
    aug_sim_raw = (anchor * z_aug).sum(dim=1, keepdim=True)
    neg_sim_raw = (anchor.unsqueeze(1) * negative_features).sum(dim=2)
    pos_logits = pos_sim_raw / temperature
    aug_logits = aug_sim_raw / temperature
    neg_logits = neg_sim_raw / temperature
    pos_logits_for_denom = pos_logits.masked_fill(~pos_valid, -float('inf'))
    aug_logits_for_denom = aug_logits.masked_fill(~has_positive.unsqueeze(1), -float('inf'))
    neg_logits_for_denom = neg_logits.masked_fill(~negative_valid, -float('inf'))
    all_logits = torch.cat([pos_logits_for_denom, aug_logits_for_denom, neg_logits_for_denom], dim=1)
    log_denom = torch.logsumexp(all_logits, dim=1, keepdim=True)
    real_pos_loss = -(pos_logits - log_denom)
    real_pos_loss = real_pos_loss.masked_fill(~pos_valid, 0.0)
    real_pos_count = pos_valid.sum(dim=1).float()
    aug_loss = -(aug_logits.squeeze(1) - log_denom.squeeze(1))
    aug_loss = torch.where(has_positive, aug_loss, torch.zeros_like(aug_loss))
    total_positive_count = real_pos_count + has_positive.float()
    per_anchor_loss = (real_pos_loss.sum(dim=1) + aug_loss) / total_positive_count.clamp_min(1.0)
    valid_anchor = total_positive_count > 0
    if valid_anchor.any():
        loss = per_anchor_loss[valid_anchor].mean()
    else:
        loss = features.sum() * 0.0
    with torch.no_grad():
        pos_sum = pos_sim_raw.masked_fill(~pos_valid, 0.0).sum()
        pos_num = pos_valid.sum()
        if has_positive.any():
            pos_sum = pos_sum + aug_sim_raw[has_positive].sum()
            pos_num = pos_num + has_positive.sum()
        mean_pos_sim = pos_sum / pos_num.clamp_min(1)
        neg_sum = neg_sim_raw.masked_fill(~negative_valid, 0.0).sum()
        neg_num = negative_valid.sum()
        mean_neg_sim = neg_sum / neg_num.clamp_min(1)
    return (loss, mean_pos_sim.detach(), mean_neg_sim.detach())

def train_target(args):
    dset_loaders = office_load_idx(args)
    args.output_dir = osp.join(args.output, 'seed' + str(args.seed), args.dset)
    os.makedirs(args.output_dir, exist_ok=True)
    args.out_file = open(osp.join(args.output_dir, args.file), 'w')
    netF = network.ResNet_FE().cuda()
    netC = network.feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).cuda()
    path_F = osp.join(args.output_dir, 'source_F.pt')
    path_C = osp.join(args.output_dir, 'source_C.pt')
    print('Loading Office-Home source model:')
    if not osp.isfile(path_F):
        raise FileNotFoundError(path_F)
    if not osp.isfile(path_C):
        raise FileNotFoundError(path_C)
    netF.load_state_dict(torch.load(path_F, map_location='cpu'))
    netC.load_state_dict(torch.load(path_C, map_location='cpu'))
    before_mean, before_overall, before_per_class = cal_acc(dset_loaders['test'], netF, netC)
    print('\n' + '=' * 70)
    print('Task {} | Before adaptation | mean-class={:.2f}% | overall={:.2f}%'.format(args.dset, before_mean, before_overall))
    print('Per-class:', before_per_class)
    print('=' * 70)
    args.out_file.write('Task {} | Before adaptation | mean-class={:.2f}% | overall={:.2f}% | Per-class: {}\n'.format(args.dset, before_mean, before_overall, before_per_class))
    args.out_file.flush()
    target_loader = dset_loaders['target']
    num_sample = len(target_loader.dataset)
    clip_label_bank, clip_conf_bank, clip_logit_bank = precompute_clip_labels(args, target_loader, num_sample)
    positive_index_bank, positive_valid_bank, perturb_source_bank, positive_count_bank, clip_p_norm_bank = build_clip_p_neighbor_bank(clip_logit_bank=clip_logit_bank, threshold=args.clip_neighbor_threshold, real_positive_k=args.real_positive_k, query_chunk=args.neighbor_query_chunk)
    clip_p_norm_bank_gpu = clip_p_norm_bank.cuda(non_blocking=True)
    param_group = []
    param_group_c = []
    param_group += [{'params': netF.feature_layers.parameters(), 'lr': args.lr * args.lr_F}]
    param_group += [{'params': netF.bottle.parameters(), 'lr': args.lr * args.lr_B}]
    param_group += [{'params': netF.bn.parameters(), 'lr': args.lr * args.lr_B}]
    param_group_c += [{'params': netC.parameters(), 'lr': args.lr * args.lr_C}]
    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)
    optimizer_c = optim.SGD(param_group_c)
    optimizer_c = op_copy(optimizer_c)
    max_iter = args.max_epoch * len(target_loader)
    iter_num = 0
    netF.train()
    netC.train()
    print('\nTraining objective:')
    print('    L_pl: CLIP-assigned prototype compactness with diagonal Mahalanobis distance')
    print('    Lcon: confidence-filtered supervision and neighborhood contrastive loss')
    print('           cosine(pre-softmax CLIP p_i, p_j) > {:.3f} -> positive'.format(args.clip_neighbor_threshold))
    print('           cosine(pre-softmax CLIP p_i, p_j) <= {:.3f} -> negative'.format(args.clip_neighbor_threshold))
    print('           positives = <=4 valid CLIP neighbors + 1 perturbed positive')
    print('           negatives = hardest samples from the COMPLETE CLIP-negative pool')
    print('    Prototype/covariance statistics refresh once per epoch; CLIP neighbor partition is fixed.\n')
    for epoch in range(1, args.max_epoch + 1):
        prototypes, diag_vars, feature_bank = update_clip_prototype_statistics(dset_loaders['prototype'], netF, clip_label_bank, clip_conf_bank, args.class_num, args.bottleneck, args.cov_reg)
        feature_bank_gpu = feature_bank.cuda(non_blocking=True)
        netF.train()
        netC.train()
        epoch_pl = 0.0
        epoch_con = 0.0
        epoch_total = 0
        pbar = tqdm(target_loader, desc='{} Epoch {}/{}'.format(args.dset, epoch, args.max_epoch))
        for inputs, _, tar_idx in pbar:
            if inputs.size(0) <= 1:
                continue
            inputs = inputs.cuda(non_blocking=True)
            tar_idx = tar_idx.long()
            clip_labels = clip_label_bank[tar_idx].cuda(non_blocking=True).long()
            clip_conf_batch = clip_conf_bank[tar_idx].cuda(non_blocking=True).float()
            iter_num += 1
            lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)
            lr_scheduler(optimizer_c, iter_num=iter_num, max_iter=max_iter)
            features = netF(inputs)
            logits = netC(features)
            ce_mask = clip_conf_batch >= 0.8
            if ce_mask.any():
                loss_con = F.cross_entropy(logits[ce_mask], clip_labels[ce_mask])
            else:
                loss_con = logits.sum() * 0.0
            loss_pl = prototype_mahalanobis_loss(features, clip_labels, prototypes, diag_vars)
            neighbor_loss, _, _ = neighborhood_contrastive_loss(features=features, tar_idx=tar_idx, feature_bank_gpu=feature_bank_gpu, clip_p_norm_bank_gpu=clip_p_norm_bank_gpu, positive_index_bank=positive_index_bank, positive_valid_bank=positive_valid_bank, perturb_source_bank=perturb_source_bank, threshold=args.clip_neighbor_threshold, temperature=args.con_temperature, negative_k=args.negative_k, perturb_noise=args.perturb_noise)
            loss_con = loss_con + args.lambda_con * neighbor_loss
            loss = loss_con + args.lambda_pl * loss_pl
            optimizer.zero_grad()
            optimizer_c.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer_c.step()
            batch_size = inputs.size(0)
            epoch_pl += loss_pl.item() * batch_size
            epoch_con += loss_con.item() * batch_size
            epoch_total += batch_size
            pbar.set_postfix({'Lcon': '{:.4f}'.format(loss_con.item()), 'Lpl': '{:.4f}'.format(loss_pl.item())})
        mean_acc, overall_acc, per_class = cal_acc(dset_loaders['test'], netF, netC)
        avg_pl = epoch_pl / max(epoch_total, 1)
        avg_con = epoch_con / max(epoch_total, 1)
        log_str = 'Task {} | Epoch {}/{} | Lcon={:.4f} | Lpl={:.4f} | target mean-class={:.2f}% | target overall={:.2f}%'.format(args.dset, epoch, args.max_epoch, avg_con, avg_pl, mean_acc, overall_acc)
        print('\n' + log_str)
        print('Per-class:', per_class)
        args.out_file.write(log_str + '\n')
        args.out_file.write('Per-class: ' + per_class + '\n')
        args.out_file.flush()
    if args.issave:
        torch.save(netF.state_dict(), osp.join(args.output_dir, 'target_F.pt'))
        torch.save(netC.state_dict(), osp.join(args.output_dir, 'target_C.pt'))
    args.out_file.close()

def parse_args():
    parser = argparse.ArgumentParser('NeRD target adaptation')
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--dset', type=str, default='a2c', choices=['a2c', 'a2p', 'a2r', 'c2a', 'c2p', 'c2r', 'p2a', 'p2c', 'p2r', 'r2a', 'r2c', 'r2p'])
    parser.add_argument('--max_epoch', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--worker', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--lr_F', type=float, default=0.1)
    parser.add_argument('--lr_B', type=float, default=1.0)
    parser.add_argument('--lr_C', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2020)
    parser.add_argument('--class_num', type=int, default=65)
    parser.add_argument('--bottleneck', type=int, default=256)
    parser.add_argument('--layer', type=str, default='wn', choices=['linear', 'wn'])
    parser.add_argument('--data_dir', type=str, default='./data/office-home')
    parser.add_argument('--output', type=str, default='./weight')
    parser.add_argument('--file', type=str, default='nerd-ViTL14-0.9.txt')
    parser.add_argument('--clip_classnames', type=str, default='./data/office-home/classname.txt')
    parser.add_argument('--issave', action='store_true')
    parser.add_argument('--clip_backbone', type=str, default='ViT-L/14')
    parser.add_argument('--clip_model_path', type=str, default='', help='Optional local CLIP checkpoint; empty means clip.load downloads it.')
    parser.add_argument('--clip_batch_size', type=int, default=64)
    parser.add_argument('--lambda_pl', type=float, default=0.01)
    parser.add_argument('--cov_reg', type=float, default=0.001)
    parser.add_argument('--clip_neighbor_threshold', type=float, default=0.9)
    parser.add_argument('--lambda_con', type=float, default=0.1)
    parser.add_argument('--neighbor_k', type=int, default=5)
    parser.add_argument('--real_positive_k', type=int, default=4)
    parser.add_argument('--negative_k', type=int, default=5)
    parser.add_argument('--negative_candidates', type=int, default=32)
    parser.add_argument('--con_temperature', type=float, default=0.07)
    parser.add_argument('--perturb_noise', type=float, default=0.1)
    parser.add_argument('--neighbor_query_chunk', type=int, default=512)
    return parser.parse_args()
if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    print('=' * 70)
    print('Task:', args.dset)
    print('CLIP:', args.clip_backbone)
    print('CLIP neighbor threshold:', args.clip_neighbor_threshold)
    print('=' * 70)
    train_target(args)
