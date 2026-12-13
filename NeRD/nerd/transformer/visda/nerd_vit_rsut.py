import argparse
import os
import os.path as osp
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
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
VISDA12_CLASSES = ['plane', 'bike', 'bus', 'car', 'horse', 'knife', 'motorcycle', 'person', 'plant', 'skateboard', 'train', 'truck']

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
def cal_acc(loader, netF, netB, netC, class_num):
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
    matrix = confusion_matrix(all_label.numpy(), predict.numpy(), labels=list(range(class_num)))
    denominator = matrix.sum(axis=1)
    acc = np.divide(matrix.diagonal(), denominator, out=np.zeros(class_num, dtype=np.float64), where=denominator != 0) * 100.0
    mean_acc = float(acc.mean())
    overall_acc = float((predict == all_label).float().mean().item() * 100.0)
    acc_str = ' '.join((str(np.round(x, 2)) for x in acc))
    return (mean_acc, overall_acc, acc_str)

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
    print('[CLIP] backbone:', args.clip_backbone, flush=True)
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
    high_conf_num = int((pseudo_conf >= args.clip_ce_thresh).sum().item())
    print('[CLIP-neighbor] raw p bank: shape={} | threshold={:.3f}'.format(tuple(clip_logit_bank.shape), args.clip_neighbor_threshold))
    print('=' * 70 + '\n')
    del clip_model
    del text_features
    torch.cuda.empty_cache()
    return (pseudo_labels, pseudo_conf, clip_logit_bank)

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
def build_clip_p_neighbor_bank(clip_logit_bank, threshold=0.9, real_positive_k=4, query_chunk=512):
    clip_p_norm_bank = F.normalize(clip_logit_bank.float(), dim=1).cpu()
    N = clip_p_norm_bank.size(0)
    if N <= 1:
        raise RuntimeError('Need at least 2 target samples.')
    positive_index_bank = torch.arange(N).view(-1, 1).repeat(1, real_positive_k)
    positive_valid_bank = torch.zeros(N, real_positive_k, dtype=torch.bool)
    perturb_source_bank = torch.arange(N, dtype=torch.long)
    positive_count_bank = torch.zeros(N, dtype=torch.long)
    device = torch.device('cuda')
    p_all = clip_p_norm_bank.to(device, non_blocking=True)
    k_eff = min(real_positive_k, N - 1)
    for st in tqdm(range(0, N, query_chunk), desc='Build CLIP-p threshold neighbors', leave=False):
        ed = min(st + query_chunk, N)
        query = p_all[st:ed]
        sim = query @ p_all.t()
        row = torch.arange(ed - st, device=device)
        self_col = torch.arange(st, ed, device=device)
        sim[row, self_col] = -float('inf')
        positive_mask = sim > threshold
        positive_count_bank[st:ed] = positive_mask.sum(dim=1).cpu()
        if k_eff > 0:
            top_val, top_idx = torch.topk(sim, k=k_eff, dim=1, largest=True)
            valid = top_val > threshold
            safe_idx = top_idx.clone()
            self_expand = self_col.view(-1, 1).expand_as(safe_idx)
            safe_idx[~valid] = self_expand[~valid]
            positive_index_bank[st:ed, :k_eff] = safe_idx.cpu()
            positive_valid_bank[st:ed, :k_eff] = valid.cpu()
            has_positive = valid.any(dim=1)
            best_positive = top_idx[:, 0]
            perturb = self_col.clone()
            perturb[has_positive] = best_positive[has_positive]
            perturb_source_bank[st:ed] = perturb.cpu()
    counts_np = positive_count_bank.numpy()
    print('[CLIP-p Neighbor] threshold={:.3f}'.format(threshold))
    print('[CLIP-p Neighbor] positive count per anchor: mean={:.2f} | median={:.1f} | min={} | max={}'.format(float(counts_np.mean()), float(np.median(counts_np)), int(counts_np.min()), int(counts_np.max())))
    no_positive = int((positive_count_bank == 0).sum().item())
    print('[CLIP-p Neighbor] no-positive anchors: {}/{} ({:.2f}%)'.format(no_positive, N, 100.0 * no_positive / max(N, 1)))
    del p_all
    torch.cuda.empty_cache()
    return (positive_index_bank, positive_valid_bank, perturb_source_bank, positive_count_bank, clip_p_norm_bank)

@torch.no_grad()
def build_perturbed_positive(anchor_features, base_positive_features, noise_scale=0.1):
    anchor_detached = F.normalize(anchor_features.detach(), dim=1)
    base = F.normalize(base_positive_features.detach(), dim=1)
    local_radius = (base - anchor_detached).norm(dim=1, keepdim=True).clamp_min(0.001)
    noise = torch.randn_like(base)
    noise = noise / noise.norm(dim=1, keepdim=True).clamp_min(1e-06)
    bounded_noise = noise * noise_scale * local_radius
    return F.normalize(base + bounded_noise, dim=1)

@torch.no_grad()
def sample_clip_p_hard_negative_features(anchor_features, tar_idx, feature_bank_gpu, clip_p_norm_bank_gpu, threshold=0.9, negative_k=5, candidate_k=32):
    device = anchor_features.device
    dtype = anchor_features.dtype
    tar_idx_gpu = tar_idx.long().to(device, non_blocking=True)
    anchor = F.normalize(anchor_features, dim=1)
    p_anchor = clip_p_norm_bank_gpu[tar_idx_gpu]
    B = anchor.size(0)
    N = feature_bank_gpu.size(0)
    D = feature_bank_gpu.size(1)
    n_candidate = max(int(candidate_k), int(negative_k))
    candidate_indices = tar_idx_gpu.view(-1, 1).repeat(1, n_candidate)
    candidate_valid = torch.zeros(B, n_candidate, device=device, dtype=torch.bool)
    filled = torch.zeros(B, device=device, dtype=torch.long)
    draw_per_round = max(128, n_candidate * 8)
    max_rounds = 64
    for _ in range(max_rounds):
        unfinished = torch.where(filled < n_candidate)[0]
        if unfinished.numel() == 0:
            break
        random_idx = torch.randint(low=0, high=N, size=(unfinished.numel(), draw_per_round), device=device)
        random_p = clip_p_norm_bank_gpu[random_idx]
        clip_sim = (p_anchor[unfinished].unsqueeze(1) * random_p).sum(dim=2)
        legal = (clip_sim <= threshold) & (random_idx != tar_idx_gpu[unfinished].unsqueeze(1))
        for local_row, batch_row in enumerate(unfinished.tolist()):
            valid_idx = random_idx[local_row][legal[local_row]]
            if valid_idx.numel() == 0:
                continue
            start = int(filled[batch_row].item())
            need = n_candidate - start
            take = min(need, int(valid_idx.numel()))
            candidate_indices[batch_row, start:start + take] = valid_idx[:take]
            candidate_valid[batch_row, start:start + take] = True
            filled[batch_row] += take
    unfinished = torch.where(filled < n_candidate)[0]
    all_indices = torch.arange(N, device=device)
    for batch_row in unfinished.tolist():
        clip_sim_all = clip_p_norm_bank_gpu @ p_anchor[batch_row]
        legal_pool = torch.where((clip_sim_all <= threshold) & (all_indices != tar_idx_gpu[batch_row]))[0]
        if legal_pool.numel() == 0:
            continue
        start = int(filled[batch_row].item())
        need = n_candidate - start
        pick = legal_pool[torch.randint(low=0, high=legal_pool.numel(), size=(need,), device=device)]
        candidate_indices[batch_row, start:start + need] = pick
        candidate_valid[batch_row, start:start + need] = True
        filled[batch_row] = n_candidate
    candidate_features = feature_bank_gpu[candidate_indices].detach()
    candidate_features = F.normalize(candidate_features, dim=2)
    candidate_sim = (anchor.unsqueeze(1) * candidate_features).sum(dim=2)
    candidate_sim = candidate_sim.masked_fill(~candidate_valid, -float('inf'))
    k_eff = min(int(negative_k), n_candidate)
    hard_val, hard_local = torch.topk(candidate_sim, k=k_eff, dim=1, largest=True)
    hard_valid = torch.isfinite(hard_val)
    gather_index = hard_local.unsqueeze(-1).expand(-1, -1, D)
    negative_features = torch.gather(candidate_features, 1, gather_index).detach()
    if k_eff < negative_k:
        pad_num = negative_k - k_eff
        pad_feat = negative_features[:, -1:, :].expand(-1, pad_num, -1)
        pad_valid = hard_valid[:, -1:].expand(-1, pad_num)
        negative_features = torch.cat([negative_features, pad_feat], dim=1)
        hard_valid = torch.cat([hard_valid, pad_valid], dim=1)
    return (negative_features.to(dtype=dtype), hard_valid)

def neighborhood_contrastive_loss(features, tar_idx, feature_bank_gpu, clip_p_norm_bank_gpu, positive_index_bank, positive_valid_bank, perturb_source_bank, threshold=0.9, temperature=0.07, negative_k=5, negative_candidates=32, perturb_noise=0.1):
    device = features.device
    anchor = F.normalize(features, dim=1)
    tar_idx_cpu = tar_idx.long().cpu()
    pos_indices = positive_index_bank[tar_idx_cpu].to(device, non_blocking=True)
    pos_valid = positive_valid_bank[tar_idx_cpu].to(device, non_blocking=True)
    perturb_indices = perturb_source_bank[tar_idx_cpu].to(device, non_blocking=True)
    real_positive_features = F.normalize(feature_bank_gpu[pos_indices].detach(), dim=2)
    perturb_source_features = feature_bank_gpu[perturb_indices].detach()
    has_positive = pos_valid.any(dim=1)
    z_aug = build_perturbed_positive(anchor_features=anchor, base_positive_features=perturb_source_features, noise_scale=perturb_noise)
    negative_features, negative_valid = sample_clip_p_hard_negative_features(anchor_features=anchor, tar_idx=tar_idx, feature_bank_gpu=feature_bank_gpu, clip_p_norm_bank_gpu=clip_p_norm_bank_gpu, threshold=threshold, negative_k=negative_k, candidate_k=negative_candidates)
    negative_features = F.normalize(negative_features, dim=2)
    real_pos_sim = (anchor.unsqueeze(1) * real_positive_features).sum(dim=2)
    aug_pos_sim = (anchor * z_aug).sum(dim=1, keepdim=True)
    neg_sim = (anchor.unsqueeze(1) * negative_features).sum(dim=2)
    real_pos_logits = real_pos_sim / temperature
    aug_pos_logits = aug_pos_sim / temperature
    neg_logits = neg_sim / temperature
    denom_real = real_pos_logits.masked_fill(~pos_valid, -float('inf'))
    denom_aug = aug_pos_logits.masked_fill(~has_positive.unsqueeze(1), -float('inf'))
    denom_neg = neg_logits.masked_fill(~negative_valid, -float('inf'))
    all_logits = torch.cat([denom_real, denom_aug, denom_neg], dim=1)
    log_denom = torch.logsumexp(all_logits, dim=1, keepdim=True)
    real_loss = -(real_pos_logits - log_denom)
    real_loss = real_loss.masked_fill(~pos_valid, 0.0)
    aug_loss = -(aug_pos_logits.squeeze(1) - log_denom.squeeze(1))
    aug_loss = torch.where(has_positive, aug_loss, torch.zeros_like(aug_loss))
    positive_count = pos_valid.sum(dim=1).float() + has_positive.float()
    per_anchor_loss = (real_loss.sum(dim=1) + aug_loss) / positive_count.clamp_min(1.0)
    valid_anchor = positive_count > 0
    if valid_anchor.any():
        loss = per_anchor_loss[valid_anchor].mean()
    else:
        loss = features.sum() * 0.0
    with torch.no_grad():
        pos_sum = real_pos_sim.masked_fill(~pos_valid, 0.0).sum()
        pos_num = pos_valid.sum()
        if has_positive.any():
            pos_sum = pos_sum + aug_pos_sim[has_positive].sum()
            pos_num = pos_num + has_positive.sum()
        mean_pos_sim = pos_sum / pos_num.clamp_min(1)
        neg_sum = neg_sim.masked_fill(~negative_valid, 0.0).sum()
        neg_num = negative_valid.sum()
        mean_neg_sim = neg_sum / neg_num.clamp_min(1)
    return (loss, mean_pos_sim.detach(), mean_neg_sim.detach())

def train_target(args):
    dset_loaders = data_load(args)
    os.makedirs(args.log_dir, exist_ok=True)
    output_log_path = osp.join(args.log_dir, args.log_file)
    args.out_file = open(output_log_path, 'w')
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
    before_mean, before_overall, before_per_class = cal_acc(dset_loaders['test'], netF, netB, netC, args.class_num)
    print('\n' + '=' * 70)
    print('Before adaptation | mean-class={:.2f}% | overall={:.2f}%'.format(before_mean, before_overall))
    print('Per-class:', before_per_class)
    print('=' * 70)
    args.out_file.write('Before adaptation | mean-class={:.2f}% | overall={:.2f}% | Per-class: {}\n'.format(before_mean, before_overall, before_per_class))
    args.out_file.flush()
    target_loader = dset_loaders['target']
    num_sample = len(target_loader.dataset)
    clip_label_bank, clip_conf_bank, clip_logit_bank = precompute_clip_labels(args, num_sample)
    positive_index_bank, positive_valid_bank, perturb_source_bank, positive_count_bank, clip_p_norm_bank = build_clip_p_neighbor_bank(clip_logit_bank=clip_logit_bank, threshold=args.clip_neighbor_threshold, real_positive_k=args.real_positive_k, query_chunk=args.neighbor_query_chunk)
    clip_p_norm_bank_gpu = clip_p_norm_bank.cuda(non_blocking=True)
    optimizer = optim.AdamW([{'params': netF.parameters(), 'lr': args.lr_backbone}, {'params': netB.parameters(), 'lr': args.lr_head}, {'params': netC.parameters(), 'lr': args.lr_head}], weight_decay=args.weight_decay)
    max_iter = args.max_epoch * len(target_loader)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iter)
    netF.train()
    netB.train()
    netC.train()
    print('\nTraining objective:')
    print('    L_pl: CLIP-assigned prototype compactness with diagonal Mahalanobis distance')
    print('    Lcon: confidence-filtered supervision and neighborhood contrastive loss')
    print('           cosine(pre-softmax p_i,p_j) > {:.3f} -> positive'.format(args.clip_neighbor_threshold))
    print('           cosine(pre-softmax p_i,p_j) <= {:.3f} -> negative'.format(args.clip_neighbor_threshold))
    print('           positives = <=4 valid CLIP neighbors + 1 perturbed positive')
    print('           negatives = random legal candidates -> hardest negative_k')
    print('    Prototype/covariance refresh once per epoch; CLIP partition is fixed.\n')
    for epoch in range(1, args.max_epoch + 1):
        prototypes, diag_vars, feature_bank = update_clip_prototype_statistics(dset_loaders['prototype'], netF, netB, clip_label_bank, clip_conf_bank, args.class_num, args.bottleneck, args.cov_reg)
        feature_bank_gpu = feature_bank.cuda(non_blocking=True)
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
            features = netB(netF(inputs))
            logits = netC(features)
            ce_mask = clip_conf_batch >= args.clip_ce_thresh
            if ce_mask.any():
                loss_con = F.cross_entropy(logits[ce_mask], clip_labels[ce_mask])
            else:
                loss_con = logits.sum() * 0.0
            loss_pl = prototype_mahalanobis_loss(features, clip_labels, prototypes, diag_vars)
            neighbor_loss, _, _ = neighborhood_contrastive_loss(features=features, tar_idx=tar_idx, feature_bank_gpu=feature_bank_gpu, clip_p_norm_bank_gpu=clip_p_norm_bank_gpu, positive_index_bank=positive_index_bank, positive_valid_bank=positive_valid_bank, perturb_source_bank=perturb_source_bank, threshold=args.clip_neighbor_threshold, temperature=args.con_temperature, negative_k=args.negative_k, negative_candidates=args.negative_candidates, perturb_noise=args.perturb_noise)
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
        mean_acc, overall_acc, per_class = cal_acc(dset_loaders['test'], netF, netB, netC, args.class_num)
        denom = max(epoch_total, 1)
        avg_pl = epoch_pl / denom
        avg_con = epoch_con / denom
        print('Epoch {}/{} | Lcon={:.4f} | Lpl={:.4f} | target mean-class={:.2f}% | target overall={:.2f}%'.format(epoch, args.max_epoch, avg_con, avg_pl, mean_acc, overall_acc))
        print('Per-class:', per_class)
        args.out_file.write('Epoch {}/{} | Lcon={:.4f} | Lpl={:.4f} | target mean-class={:.2f}% | target overall={:.2f}% | Per-class: {}\n'.format(epoch, args.max_epoch, avg_con, avg_pl, mean_acc, overall_acc, per_class))
        args.out_file.flush()
        del feature_bank_gpu
        torch.cuda.empty_cache()
    if args.issave:
        save_dir = osp.join(args.output, 'transformer_clipP09_tcc_pl_neighbor_con', str(args.seed))
        osp.makedirs(save_dir, exist_ok=True)
        torch.save(netF.state_dict(), osp.join(save_dir, 'target_F.pt'))
        torch.save(netB.state_dict(), osp.join(save_dir, 'target_B.pt'))
        torch.save(netC.state_dict(), osp.join(save_dir, 'target_C.pt'))
    args.out_file.close()

def parse_args():
    parser = argparse.ArgumentParser('DINOv2 ViT-B/14 + CLIP semantic partition NeRD')
    parser.add_argument('--gpu_id', type=str, default='1')
    parser.add_argument('--s', type=int, default=0)
    parser.add_argument('--t', type=int, default=1)
    parser.add_argument('--max_epoch', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--worker', type=int, default=8)
    parser.add_argument('--dset', type=str, default='visda-2017')
    parser.add_argument('--backbone', type=str, default='vit_base_patch14_dinov2.lvd142m')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--model_dir', type=str, default='./models/')
    parser.add_argument('--model_prefix', type=str, default='rust_source', help='Loads rust_source_F.pt / rust_source_B.pt / rust_source_C.pt')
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
    parser.add_argument('--clip_backbone', type=str, default='RN101')
    parser.add_argument('--clip_model_path', type=str, default='', help='Optional local CLIP checkpoint.')
    parser.add_argument('--clip_batch_size', type=int, default=64)
    parser.add_argument('--clip_ce_thresh', type=float, default=0.8)
    parser.add_argument('--clip_classnames', type=str, default='')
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
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--log_dir', type=str, default='./output')
    parser.add_argument('--log_file', type=str, default='transformer_rsut_rn101.txt')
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
    args.s_dset_path = args.folder + args.dset + '/' + names[args.s] + '_rs.txt'
    args.t_dset_path = args.folder + args.dset + '/' + names[args.t] + '_ut.txt'
    args.test_dset_path = args.folder + args.dset + '/' + names[args.t] + '_ut.txt'
    print('=' * 70)
    print('Dataset:', args.dset)
    print('Transformer model prefix:', args.model_prefix)
    print('Target backbone:', args.backbone)
    print('CLIP backbone:', args.clip_backbone)
    print('CLIP neighbor threshold:', args.clip_neighbor_threshold)
    print('=' * 70)
    train_target(args)
