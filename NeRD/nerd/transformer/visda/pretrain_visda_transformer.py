import argparse
import random
from pathlib import Path
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_list import ImageList
import network_transformer as network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', default='0')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--source_list', default='train_list.txt')
    parser.add_argument('--model_dir', default='./models')
    parser.add_argument('--model_prefix', default='visda')
    parser.add_argument('--backbone', default='vit_base_patch14_dinov2.lvd142m')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--bottleneck', type=int, default=256)
    parser.add_argument('--classifier', default='bn', choices=['bn', 'ori'])
    parser.add_argument('--layer', default='wn', choices=['wn', 'linear'])
    parser.add_argument('--max_epoch', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--worker', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2020)
    parser.add_argument('--lr_backbone', type=float, default=1e-5)
    parser.add_argument('--lr_head', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    root = Path(args.data_dir).resolve() / 'visda-2017'
    lines = []
    for line in (root / args.source_list).read_text().splitlines():
        if not line.strip():
            continue
        path, label = line.split()
        lines.append(f'{root / path} {label}')
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size)), transforms.RandomResizedCrop(args.img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    test_transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size)), transforms.ToTensor(), normalize])
    train_loader = DataLoader(ImageList(lines, transform=train_transform), batch_size=args.batch_size, shuffle=True, num_workers=args.worker)
    test_loader = DataLoader(ImageList(lines, transform=test_transform), batch_size=args.batch_size * 2, shuffle=False, num_workers=args.worker)
    netF = network.TransformerBase(model_name=args.backbone, pretrained=True, img_size=args.img_size).cuda()
    netB = network.feat_bootleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).cuda()
    netC = network.feat_classifier(class_num=12, bottleneck_dim=args.bottleneck, type=args.layer).cuda()
    model = nn.Sequential(netF, netB, netC)
    optimizer = torch.optim.AdamW([{'params': netF.parameters(), 'lr': args.lr_backbone}, {'params': netB.parameters(), 'lr': args.lr_head}, {'params': netC.parameters(), 'lr': args.lr_head}], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.max_epoch * len(train_loader)))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    out = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        for x, y in train_loader:
            if len(x) == 1 and args.classifier == 'bn':
                continue
            x, y = x.cuda(), y.long().cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                y = y.long().cuda()
                correct += (model(x.cuda()).argmax(1) == y).sum().item()
                total += y.numel()
        acc = correct / max(total, 1)
        print(f'Epoch {epoch}/{args.max_epoch} | source accuracy={100 * acc:.2f}%')
        if acc >= best:
            best = acc
            for suffix, module in zip(('F', 'B', 'C'), (netF, netB, netC)):
                torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, out / f'{args.model_prefix}_{suffix}.pt')


if __name__ == '__main__':
    main()
