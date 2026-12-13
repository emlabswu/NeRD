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
from torch.utils.data import DataLoader
from torchvision import transforms
import network_transformer as network
from data_list import ImageList_idx
try:
    import clip
except Exception:
    clip = None

def image_train(img_size=224):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])

def image_test(img_size=224):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), normalize])

def data_load(args):
    txt_tar = open(args.t_dset_path).readlines()
    txt_test = open(args.test_dset_path).readlines()
    txt_tar = [args.folder + args.dset + '/' + s for s in txt_tar]
    txt_test = [args.folder + args.dset + '/' + s for s in txt_test]
    target_set = ImageList_idx(txt_tar, transform=image_train(args.img_size))
    test_set = ImageList_idx(txt_test, transform=image_test(args.img_size))
    prototype_set = ImageList_idx(txt_tar, transform=image_test(args.img_size))
    target_loader = DataLoader(target_set, batch_size=args.batch_size, shuffle=True, num_workers=args.worker, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size * 3, shuffle=False, num_workers=args.worker, drop_last=False)
    prototype_loader = DataLoader(prototype_set, batch_size=args.batch_size * 3, shuffle=False, num_workers=args.worker, drop_last=False)
    return {'target': target_loader, 'test': test_loader, 'prototype': prototype_loader}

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
    if args.dset == 'visda-2017':
        return VISDA12_CLASSES
    if args.clip_classnames:
        if not osp.isfile(args.clip_classnames):
            raise FileNotFoundError(args.clip_classnames)
        with open(args.clip_classnames, 'r') as f:
            names = [x.strip() for x in f if x.strip()]
        if len(names) != args.class_num:
            raise ValueError('classnames={} but class_num={}'.format(len(names), args.class_num))
        return names
    raise ValueError('For non-VisDA datasets, provide --clip_classnames.')

def build_target_image_paths(args):
    dataset_root = osp.dirname(args.t_dset_path)
    paths = []
    with open(args.t_dset_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel = line.split()[0].replace('\\_', '_')
            if osp.isabs(rel):
                image_path = rel
            else:
                image_path = osp.join(dataset_root, rel)
            paths.append(image_path)
    return paths

@torch.no_grad()
def precompute_clip_labels(args, num_sample):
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
    image_paths = build_target_image_paths(args)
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
    dset_loaders = data_load(args)
    netF = network.TransformerBase(model_name=args.backbone, pretrained=False, img_size=args.img_size).cuda()
    netB = network.feat_bootleneck(type=args.classifier, feature_dim=netF.in_features, bottleneck_dim=args.bottleneck).cuda()
    netC = network.feat_classifier(type=args.layer, class_num=args.class_num, bottleneck_dim=args.bottleneck).cuda()
    path_F = osp.join(args.model_dir, f'{args.model_prefix}_F.pt')
    path_B = osp.join(args.model_dir, f'{args.model_prefix}_B.pt')
    path_C = osp.join(args.model_dir, f'{args.model_prefix}_C.pt')
    for path in (path_F, path_B, path_C):
        if not osp.isfile(path):
            raise FileNotFoundError('Cannot find source checkpoint: ' + path)
    print('=' * 70)
    print('Loading DINOv2-224 source model')
    print('Backbone:', args.backbone)
    print('Image size:', args.img_size)
    netF.load_state_dict(torch.load(path_F, map_location='cpu'), strict=True)
    netB.load_state_dict(torch.load(path_B, map_location='cpu'), strict=True)
    netC.load_state_dict(torch.load(path_C, map_location='cpu'), strict=True)
    print('Transformer source checkpoints loaded successfully.')
    print('=' * 70)
    before_mean, before_overall, before_per_class = cal_acc(dset_loaders['test'], netF, netB, netC)
    print('\n' + '=' * 70)
    print('Before adaptation | mean-class={:.2f}% | overall={:.2f}%'.format(before_mean, before_overall))
    print('Per-class:', before_per_class)
    print('=' * 70)
    target_loader = dset_loaders['target']
    num_sample = len(target_loader.dataset)
    clip_label_bank, clip_conf_bank = precompute_clip_labels(args, num_sample)
    optimizer = optim.AdamW([{'params': netF.parameters(), 'lr': args.lr_backbone}, {'params': netB.parameters(), 'lr': args.lr_head}, {'params': netC.parameters(), 'lr': args.lr_head}], weight_decay=args.weight_decay)
    max_iter = args.max_epoch * len(target_loader)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iter)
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
        pbar = tqdm(target_loader, desc='Epoch {}/{}'.format(epoch, args.max_epoch))
        for inputs, _, tar_idx in pbar:
            if inputs.size(0) == 1 and args.classifier == 'bn':
                continue
            inputs = inputs.cuda(non_blocking=True)
            tar_idx = tar_idx.long()
            clip_labels = clip_label_bank[tar_idx].cuda(non_blocking=True).long()
            clip_conf_batch = clip_conf_bank[tar_idx].cuda(non_blocking=True).float()
            iter_num += 1
            features = netB(netF(inputs))
            logits = netC(features)
            ce_mask = clip_conf_batch >= args.clip_ce_thresh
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
        print('Epoch {}/{} | Lcon={:.4f} | Lpl={:.4f} | target mean-class={:.2f}% | target overall={:.2f}%'.format(epoch, args.max_epoch, avg_con, avg_pl, mean_acc, overall_acc))
        print('Per-class:', per_class)
    if args.issave:
        save_dir = osp.join(args.output, 'transformer_clip08_tcc_pl_neighbor_con', str(args.seed))
        osp.makedirs(save_dir, exist_ok=True)
        torch.save(netF.state_dict(), osp.join(save_dir, 'target_F.pt'))
        torch.save(netB.state_dict(), osp.join(save_dir, 'target_B.pt'))
        torch.save(netC.state_dict(), osp.join(save_dir, 'target_C.pt'))

def parse_args():
    parser = argparse.ArgumentParser('NeRD target adaptation')
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--s', type=int, default=0)
    parser.add_argument('--t', type=int, default=1)
    parser.add_argument('--max_epoch', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--worker', type=int, default=8)
    parser.add_argument('--dset', type=str, default='visda-2017')
    parser.add_argument('--backbone', type=str, default='vit_base_patch14_dinov2.lvd142m')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--model_dir', type=str, default='./models')
    parser.add_argument('--model_prefix', type=str, default='visda', help='Loads visda_F.pt / visda_B.pt / visda_C.pt')
    parser.add_argument('--lr_backbone', type=float, default=1e-06)
    parser.add_argument('--lr_head', type=float, default=1e-05)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2019)
    parser.add_argument('--bottleneck', type=int, default=256)
    parser.add_argument('--layer', type=str, default='wn', choices=['linear', 'wn'])
    parser.add_argument('--classifier', type=str, default='bn', choices=['ori', 'bn'])
    parser.add_argument('--output', type=str, default='./output/target')
    parser.add_argument('--issave', action='store_true')
    parser.add_argument('--clip_backbone', type=str, default='ViT-L/14')
    parser.add_argument('--clip_model_path', type=str, default='', help='Optional local CLIP checkpoint. Leave empty to let clip.load download ViT-L/14 automatically.')
    parser.add_argument('--clip_batch_size', type=int, default=64)
    parser.add_argument('--clip_ce_thresh', type=float, default=0.8, help='Minimum CLIP confidence for the supervised component of Lcon.')
    parser.add_argument('--clip_classnames', type=str, default='')
    parser.add_argument('--lambda_pl', type=float, default=0.01, help='Weight of prototype compactness loss L_pl.')
    parser.add_argument('--cov_reg', type=float, default=0.001, help='Floor/regularization for class-wise diagonal covariance.')
    parser.add_argument('--lambda_con', type=float, default=0.1, help='Weight of the neighborhood component within Lcon.')
    parser.add_argument('--neighbor_k', type=int, default=5, help='K used to define same-class reciprocal KNN.')
    parser.add_argument('--real_positive_k', type=int, default=4, help='Four real positives + one perturbed feature = five positives.')
    parser.add_argument('--negative_k', type=int, default=5, help='Number of hard different-class negatives per anchor.')
    parser.add_argument('--negative_candidates', type=int, default=32, help='Random different-class candidate pool before hard-negative selection.')
    parser.add_argument('--con_temperature', type=float, default=0.07, help='Temperature of multi-positive contrastive loss.')
    parser.add_argument('--perturb_noise', type=float, default=0.1, help='Maximum local perturbation scale for the synthetic positive.')
    parser.add_argument('--neighbor_query_chunk', type=int, default=512, help='Chunk size for class-wise reciprocal KNN construction.')
    parser.add_argument('--data_dir', type=str, default='./data')
    return parser.parse_args()
if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    if args.dset == 'visda-2017':
        names = ['train', 'validation']
        args.class_num = 12
    elif args.dset == 'office-home':
        names = ['Art', 'Clipart', 'Product', 'RealWorld']
        args.class_num = 65
    else:
        raise ValueError('Unsupported dataset: ' + args.dset)
    args.folder = osp.join(args.data_dir, '')
    args.s_dset_path = args.folder + args.dset + '/' + names[args.s] + '_list.txt'
    args.t_dset_path = args.folder + args.dset + '/' + names[args.t] + '_list.txt'
    args.test_dset_path = args.folder + args.dset + '/' + names[args.t] + '_list.txt'
    print('=' * 70)
    print('Dataset:', args.dset)
    print('Transformer model prefix:', args.model_prefix)
    print('CLIP backbone:', args.clip_backbone)
    print('=' * 70)
    train_target(args)
