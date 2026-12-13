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
import network_transformer224 as network

def transformer_image_train(img_size=224):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def transformer_image_test(img_size=224):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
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
    target_train = ImageList_idx(t_lines, transform=transformer_image_train(args.img_size))
    target_test = ImageList_idx(t_lines, transform=transformer_image_test(args.img_size))
    prototype_set = ImageList_idx(t_lines, transform=transformer_image_test(args.img_size))
    target_loader = DataLoader(target_train, batch_size=args.batch_size, shuffle=True, num_workers=args.worker, pin_memory=True, drop_last=False)
    test_loader = DataLoader(target_test, batch_size=args.batch_size * 3, shuffle=False, num_workers=args.worker, pin_memory=True, drop_last=False)
    prototype_loader = DataLoader(prototype_set, batch_size=args.batch_size * 3, shuffle=False, num_workers=args.worker, pin_memory=True, drop_last=False)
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
def cal_acc(loader, netF, netB, netC):
    netF.eval()
    netB.eval()
    netC.eval()
    all_output = []
    all_label = []
    for inputs, labels, _ in loader:
        inputs = inputs.cuda(non_blocking=True)
        features = netB(netF(inputs))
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
    for start in tqdm(range(0, num_sample, args.clip_batch_size), desc='CLIP ViT-L/14 pseudo labels'):
        end = min(start + args.clip_batch_size, num_sample)
        images = [clip_preprocess(Image.open(path).convert('RGB')) for path in image_paths[start:end]]
        images = torch.stack(images).to(device, non_blocking=True)
        image_features = clip_model.encode_image(images).float()
        image_features = F.normalize(image_features, dim=-1)
        logits = clip_model.logit_scale.exp().float() * image_features @ text_features.t()
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        pseudo_labels[start:end] = pred.cpu()
        pseudo_conf[start:end] = conf.cpu()
    counts = torch.bincount(pseudo_labels, minlength=args.class_num)
    print('[CLIP] pseudo-label counts:', counts.tolist())
    print('[CLIP] mean confidence: {:.4f}'.format(pseudo_conf.mean().item()))
    high_conf_num = int((pseudo_conf >= 0.8).sum().item())
    print('[CLIP] conf>=0.8 samples: {}/{} ({:.2f}%)'.format(high_conf_num, num_sample, 100.0 * high_conf_num / max(num_sample, 1)))
    print('=' * 70 + '\n')
    del clip_model
    del text_features
    torch.cuda.empty_cache()
    return (pseudo_labels, pseudo_conf)

@torch.no_grad()
def update_clip_prototype_statistics(loader, netF, netB, clip_label_bank, clip_conf_bank, class_num, bottleneck_dim, cov_reg=0.001):
    netF.eval()
    netB.eval()
    num_sample = len(loader.dataset)
    feature_bank = torch.empty(num_sample, bottleneck_dim, dtype=torch.float32)
    for inputs, _, indices in tqdm(loader, desc='Refresh CLIP class prototypes', leave=False):
        inputs = inputs.cuda(non_blocking=True)
        features = netB(netF(inputs))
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
def build_reciprocal_positive_bank(feature_bank, clip_label_bank, class_num, neighbor_k=5, real_positive_k=4, query_chunk=512):
    feature_bank = feature_bank.float().cpu()
    labels = clip_label_bank.long().cpu()
    N = feature_bank.size(0)
    positive_index_bank = torch.empty(N, real_positive_k, dtype=torch.long)
    perturb_source_bank = torch.empty(N, dtype=torch.long)
    reciprocal_count_bank = torch.zeros(N, dtype=torch.long)
    positive_index_bank[:] = torch.arange(N).view(-1, 1)
    perturb_source_bank[:] = torch.arange(N)
    device = torch.device('cuda')
    for c in range(class_num):
        class_idx = torch.where(labels == c)[0]
        n_c = int(class_idx.numel())
        if n_c <= 1:
            continue
        class_features = feature_bank[class_idx].to(device, non_blocking=True)
        k_eff = min(neighbor_k, n_c - 1)
        local_knn = torch.empty(n_c, k_eff, dtype=torch.long)
        for st in range(0, n_c, query_chunk):
            ed = min(st + query_chunk, n_c)
            query = class_features[st:ed]
            sim = query @ class_features.t()
            row = torch.arange(ed - st, device=device)
            col = torch.arange(st, ed, device=device)
            sim[row, col] = -float('inf')
            _, idx_local = torch.topk(sim, k=k_eff, dim=1, largest=True)
            local_knn[st:ed] = idx_local.cpu()
        for local_i in range(n_c):
            candidates = local_knn[local_i]
            reciprocal = []
            asymmetric = []
            for local_j_tensor in candidates:
                local_j = int(local_j_tensor.item())
                reverse_neighbors = local_knn[local_j]
                is_reciprocal = bool((reverse_neighbors == local_i).any().item())
                global_j = int(class_idx[local_j].item())
                if is_reciprocal:
                    reciprocal.append(global_j)
                else:
                    asymmetric.append(global_j)
            used_reciprocal = reciprocal[:real_positive_k]
            y = len(used_reciprocal)
            need_asym = real_positive_k - y
            selected = used_reciprocal + asymmetric[:need_asym]
            if len(selected) == 0:
                nearest_global = int(class_idx[candidates[0]].item())
                selected = [nearest_global]
            while len(selected) < real_positive_k:
                selected.append(selected[-1])
            selected = selected[:real_positive_k]
            global_i = int(class_idx[local_i].item())
            positive_index_bank[global_i] = torch.tensor(selected, dtype=torch.long)
            reciprocal_count_bank[global_i] = min(y, real_positive_k)
            if len(reciprocal) > 0:
                perturb_source_bank[global_i] = reciprocal[0]
            else:
                perturb_source_bank[global_i] = selected[0]
        del class_features
        torch.cuda.empty_cache()
    used_counts = torch.bincount(reciprocal_count_bank, minlength=real_positive_k + 1)
    print('[Neighbor] reciprocal positives used per anchor (0..{}): {}'.format(real_positive_k, used_counts.tolist()))
    return (positive_index_bank, perturb_source_bank, reciprocal_count_bank)

@torch.no_grad()
def build_perturbed_positive(anchor_features, real_positive_features, perturb_source_features, noise_scale=0.1):
    anchor_detached = F.normalize(anchor_features.detach(), dim=1)
    base = F.normalize(perturb_source_features.detach(), dim=1)
    real_pos = F.normalize(real_positive_features.detach(), dim=2)
    local_std = real_pos.std(dim=1, unbiased=False).clamp_min(0.0001)
    raw_noise = torch.randn_like(base) * local_std
    local_radius = (base - anchor_detached).norm(dim=1, keepdim=True).clamp_min(0.001)
    noise_norm = raw_noise.norm(dim=1, keepdim=True).clamp_min(1e-06)
    max_noise_norm = noise_scale * local_radius
    scale = torch.minimum(torch.ones_like(noise_norm), max_noise_norm / noise_norm)
    bounded_noise = raw_noise * scale
    z_aug = F.normalize(base + bounded_noise, dim=1)
    return z_aug

def sample_hard_negative_features(anchor_features, anchor_labels, feature_bank, clip_label_bank, negative_k=5, candidate_k=32):
    device = anchor_features.device
    labels_cpu = clip_label_bank.long().cpu()
    bank_cpu = feature_bank.float().cpu()
    B = anchor_features.size(0)
    D = anchor_features.size(1)
    neg_features = torch.empty(B, negative_k, D, device=device, dtype=anchor_features.dtype)
    anchor_norm = F.normalize(anchor_features, dim=1)
    unique_classes = torch.unique(anchor_labels.detach().cpu())
    for c_tensor in unique_classes:
        c = int(c_tensor.item())
        rows_cpu = torch.where(anchor_labels.detach().cpu() == c)[0]
        if rows_cpu.numel() == 0:
            continue
        negative_pool = torch.where(labels_cpu != c)[0]
        if negative_pool.numel() == 0:
            rows = rows_cpu.to(device)
            neg_features[rows] = anchor_norm[rows].detach().unsqueeze(1).expand(-1, negative_k, -1)
            continue
        rows = rows_cpu.to(device)
        n_candidate = max(negative_k, candidate_k)
        random_pos = torch.randint(low=0, high=negative_pool.numel(), size=(rows_cpu.numel(), n_candidate))
        candidate_indices = negative_pool[random_pos]
        candidate_features = bank_cpu[candidate_indices].to(device, non_blocking=True)
        candidate_features = F.normalize(candidate_features, dim=2)
        similarities = (anchor_norm[rows].unsqueeze(1) * candidate_features).sum(dim=2)
        k_eff = min(negative_k, n_candidate)
        _, hard_local = torch.topk(similarities, k=k_eff, dim=1, largest=True)
        gather_index = hard_local.unsqueeze(-1).expand(-1, -1, D)
        selected = torch.gather(candidate_features, 1, gather_index).detach()
        if k_eff < negative_k:
            pad = selected[:, -1:, :].expand(-1, negative_k - k_eff, -1)
            selected = torch.cat([selected, pad], dim=1)
        neg_features[rows] = selected
    return neg_features

def neighborhood_contrastive_loss(features, tar_idx, clip_labels, feature_bank, clip_label_bank, positive_index_bank, perturb_source_bank, temperature=0.07, negative_k=5, negative_candidates=32, perturb_noise=0.1):
    device = features.device
    anchor = F.normalize(features, dim=1)
    tar_idx_cpu = tar_idx.long().cpu()
    pos_indices = positive_index_bank[tar_idx_cpu]
    perturb_indices = perturb_source_bank[tar_idx_cpu]
    real_positive_features = feature_bank[pos_indices].to(device, non_blocking=True)
    real_positive_features = F.normalize(real_positive_features, dim=2).detach()
    perturb_source_features = feature_bank[perturb_indices].to(device, non_blocking=True)
    z_aug = build_perturbed_positive(anchor_features=anchor, real_positive_features=real_positive_features, perturb_source_features=perturb_source_features, noise_scale=perturb_noise)
    positive_features = torch.cat([real_positive_features, z_aug.unsqueeze(1)], dim=1)
    negative_features = sample_hard_negative_features(anchor_features=anchor, anchor_labels=clip_labels, feature_bank=feature_bank, clip_label_bank=clip_label_bank, negative_k=negative_k, candidate_k=negative_candidates)
    pos_logits = (anchor.unsqueeze(1) * positive_features).sum(dim=2) / temperature
    neg_logits = (anchor.unsqueeze(1) * negative_features).sum(dim=2) / temperature
    all_logits = torch.cat([pos_logits, neg_logits], dim=1)
    log_denom = torch.logsumexp(all_logits, dim=1, keepdim=True)
    loss_per_positive = -(pos_logits - log_denom)
    loss = loss_per_positive.mean()
    with torch.no_grad():
        pos_sim = (pos_logits * temperature).mean()
        neg_sim = (neg_logits * temperature).mean()
    return (loss, pos_sim.detach(), neg_sim.detach())

def train_target(args):
    dset_loaders = office_load_idx(args)
    args.output_dir = osp.join(args.output, args.dset)
    os.makedirs(args.output_dir, exist_ok=True)
    args.out_file = open(osp.join(args.output_dir, args.file), 'w')
    netF = network.TransformerBase(model_name=args.backbone, pretrained=False, img_size=args.img_size).cuda()
    netB = network.feat_bootleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).cuda()
    netC = network.feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).cuda()
    path_F = osp.join(args.output_dir, 'source_F.pt')
    path_B = osp.join(args.output_dir, 'source_B.pt')
    path_C = osp.join(args.output_dir, 'source_C.pt')
    print('Loading Office-Home Transformer source model:')
    for path in (path_F, path_B, path_C):
        if not osp.isfile(path):
            raise FileNotFoundError(path)
    netF.load_state_dict(torch.load(path_F, map_location='cpu'), strict=True)
    netB.load_state_dict(torch.load(path_B, map_location='cpu'), strict=True)
    netC.load_state_dict(torch.load(path_C, map_location='cpu'), strict=True)
    before_mean, before_overall, before_per_class = cal_acc(dset_loaders['test'], netF, netB, netC)
    print('\n' + '=' * 70)
    print('Task {} | Before adaptation | mean-class={:.2f}% | overall={:.2f}%'.format(args.dset, before_mean, before_overall))
    print('Per-class:', before_per_class)
    print('=' * 70)
    args.out_file.write('Task {} | Before adaptation | mean-class={:.2f}% | overall={:.2f}% | Per-class: {}\n'.format(args.dset, before_mean, before_overall, before_per_class))
    args.out_file.flush()
    target_loader = dset_loaders['target']
    num_sample = len(target_loader.dataset)
    clip_label_bank, clip_conf_bank = precompute_clip_labels(args, target_loader, num_sample)
    optimizer = optim.AdamW([{'params': netF.parameters(), 'lr': args.lr_backbone}, {'params': netB.parameters(), 'lr': args.lr_head}, {'params': netC.parameters(), 'lr': args.lr_head}], weight_decay=args.weight_decay)
    print('[Optimizer] AdamW | F lr={} | B/C lr={} | wd={} | grad_clip={}'.format(args.lr_backbone, args.lr_head, args.weight_decay, args.grad_clip))
    max_iter = args.max_epoch * len(target_loader)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_iter, 1))
    iter_num = 0
    netF.train()
    netB.train()
    netC.train()
    print('\nTraining objective:')
    print('    L_pl: CLIP-assigned prototype compactness with diagonal Mahalanobis distance')
    print('    Lcon: confidence-filtered supervision and neighborhood contrastive loss')
    print('           positives = 4 real same-class neighbors + 1 perturbed positive')
    print('           negatives = hard different-class non-neighbors')
    print('    Prototype/covariance/neighborhood statistics are refreshed once per epoch.\n')
    for epoch in range(1, args.max_epoch + 1):
        prototypes, diag_vars, feature_bank = update_clip_prototype_statistics(dset_loaders['prototype'], netF, netB, clip_label_bank, clip_conf_bank, args.class_num, args.bottleneck, args.cov_reg)
        positive_index_bank, perturb_source_bank, reciprocal_count_bank = build_reciprocal_positive_bank(feature_bank=feature_bank, clip_label_bank=clip_label_bank, class_num=args.class_num, neighbor_k=args.neighbor_k, real_positive_k=args.real_positive_k, query_chunk=args.neighbor_query_chunk)
        netF.train()
        netB.train()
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
            features = netB(netF(inputs))
            logits = netC(features)
            ce_mask = clip_conf_batch >= 0.8
            if ce_mask.any():
                loss_con = F.cross_entropy(logits[ce_mask], clip_labels[ce_mask])
            else:
                loss_con = logits.sum() * 0.0
            loss_pl = prototype_mahalanobis_loss(features, clip_labels, prototypes, diag_vars)
            neighbor_loss, _, _ = neighborhood_contrastive_loss(features=features, tar_idx=tar_idx, clip_labels=clip_labels, feature_bank=feature_bank, clip_label_bank=clip_label_bank, positive_index_bank=positive_index_bank, perturb_source_bank=perturb_source_bank, temperature=args.con_temperature, negative_k=args.negative_k, negative_candidates=args.negative_candidates, perturb_noise=args.perturb_noise)
            loss_con = loss_con + args.lambda_con * neighbor_loss
            loss = loss_con + args.lambda_pl * loss_pl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(list(netF.parameters()) + list(netB.parameters()) + list(netC.parameters()), args.grad_clip)
            optimizer.step()
            scheduler.step()
            batch_size = inputs.size(0)
            epoch_pl += loss_pl.item() * batch_size
            epoch_con += loss_con.item() * batch_size
            epoch_total += batch_size
            pbar.set_postfix({'Lcon': '{:.4f}'.format(loss_con.item()), 'Lpl': '{:.4f}'.format(loss_pl.item())})
        mean_acc, overall_acc, per_class = cal_acc(dset_loaders['test'], netF, netB, netC)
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
        torch.save(netB.state_dict(), osp.join(args.output_dir, 'target_B.pt'))
        torch.save(netC.state_dict(), osp.join(args.output_dir, 'target_C.pt'))
    args.out_file.close()

def parse_args():
    parser = argparse.ArgumentParser('NeRD target adaptation')
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--dset', type=str, default='a2c', choices=['a2c', 'a2p', 'a2r', 'c2a', 'c2p', 'c2r', 'p2a', 'p2c', 'p2r', 'r2a', 'r2c', 'r2p'])
    parser.add_argument('--max_epoch', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--worker', type=int, default=4)
    parser.add_argument('--lr_backbone', type=float, default=1e-06)
    parser.add_argument('--lr_head', type=float, default=1e-05)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2020)
    parser.add_argument('--class_num', type=int, default=65)
    parser.add_argument('--bottleneck', type=int, default=256)
    parser.add_argument('--backbone', type=str, default='vit_base_patch14_dinov2.lvd142m')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--classifier', type=str, default='bn', choices=['ori', 'bn'])
    parser.add_argument('--layer', type=str, default='wn', choices=['linear', 'wn'])
    parser.add_argument('--data_dir', type=str, default='./data/office-home')
    parser.add_argument('--output', type=str, default='./output')
    parser.add_argument('--file', type=str, default='clip08_tcc_40epoch.txt')
    parser.add_argument('--clip_classnames', type=str, default='./data/office-home/classname.txt')
    parser.add_argument('--issave', action='store_true')
    parser.add_argument('--clip_backbone', type=str, default='ViT-L/14')
    parser.add_argument('--clip_model_path', type=str, default='', help='Optional local CLIP checkpoint; empty means clip.load downloads it.')
    parser.add_argument('--clip_batch_size', type=int, default=64)
    parser.add_argument('--lambda_pl', type=float, default=0.01)
    parser.add_argument('--cov_reg', type=float, default=0.001)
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
    torch.backends.cudnn.benchmark = False
    print('=' * 70)
    print('Task:', args.dset)
    print('CLIP:', args.clip_backbone)
    print('=' * 70)
    train_target(args)
