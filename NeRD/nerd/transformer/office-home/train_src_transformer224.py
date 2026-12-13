import argparse
import os
import os.path as osp
import random
import shutil
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from utils import make_dataset, rgb_loader
import network_transformer224 as network
OFFICE_HOME_DOMAIN = {'a': 'Art', 'c': 'Clipart', 'p': 'Product', 'r': 'Real_World'}

class ImageList(Dataset):

    def __init__(self, image_list, labels=None, transform=None):
        self.imgs = make_dataset(image_list, labels)
        self.transform = transform
        if len(self.imgs) == 0:
            raise RuntimeError('Empty image list.')

    def __getitem__(self, index):
        path, target = self.imgs[index]
        img = rgb_loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return (img, target)

    def __len__(self):
        return len(self.imgs)

def image_train(img_size=224):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def image_test(img_size=224):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def office_source_load(args):
    if '2' not in args.dset:
        raise ValueError('Task must look like a2c/a2p/.../r2p: ' + args.dset)
    ss, tt = args.dset.lower().split('2', 1)
    if ss not in OFFICE_HOME_DOMAIN or tt not in OFFICE_HOME_DOMAIN or ss == tt:
        raise ValueError('Invalid Office-Home task: ' + args.dset)
    s_path = osp.join(args.data_dir, OFFICE_HOME_DOMAIN[ss] + '.txt')
    t_path = osp.join(args.data_dir, OFFICE_HOME_DOMAIN[tt] + '.txt')
    if not osp.isfile(s_path):
        raise FileNotFoundError(s_path)
    if not osp.isfile(t_path):
        raise FileNotFoundError(t_path)
    with open(s_path, 'r') as f:
        src_lines = f.readlines()
    with open(t_path, 'r') as f:
        tgt_lines = f.readlines()
    source_tr = ImageList(src_lines, transform=image_train(args.img_size))
    source_te = ImageList(src_lines, transform=image_test(args.img_size))
    target_te = ImageList(tgt_lines, transform=image_test(args.img_size))
    print('[Data] source={} samples | target={} samples'.format(len(source_tr), len(target_te)))
    return {'source_tr': DataLoader(source_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.worker, pin_memory=True, drop_last=False), 'source_te': DataLoader(source_te, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.worker, pin_memory=True, drop_last=False), 'test': DataLoader(target_te, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.worker, pin_memory=True, drop_last=False)}

@torch.no_grad()
def cal_acc(loader, netF, netB, netC):
    netF.eval()
    netB.eval()
    netC.eval()
    all_logits = []
    all_labels = []
    for inputs, labels in loader:
        inputs = inputs.cuda(non_blocking=True)
        features = netF(inputs)
        features = netB(features)
        logits = netC(features)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels.long().cpu())
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    pred = logits.argmax(dim=1)
    return (pred == labels).float().mean().item()

def build_model(args, pretrained=True):
    netF = network.TransformerBase(model_name=args.backbone, pretrained=pretrained, pretrained_path=args.pretrained_path if pretrained else None, img_size=args.img_size).cuda()
    netB = network.feat_bootleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).cuda()
    netC = network.feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).cuda()
    if netF.in_features != 768:
        print('[Warning] Expected DINOv2 ViT-B feature dim 768, got', netF.in_features)
    return (netF, netB, netC)

def train_source(args):
    loaders = office_source_load(args)
    netF, netB, netC = build_model(args, pretrained=True)
    print('[Model] F = DINOv2 ViT-B/14 @224')
    print('[Model] B = {} -> {} + {}'.format(netF.in_features, args.bottleneck, args.classifier))
    print('[Model] C = {} -> {} ({})'.format(args.bottleneck, args.class_num, args.layer))
    print('[Optimizer] AdamW | F lr={} | B/C lr={} | wd={}'.format(args.lr_backbone, args.lr_head, args.weight_decay))
    optimizer = optim.AdamW([{'params': netF.parameters(), 'lr': args.lr_backbone}, {'params': netB.parameters(), 'lr': args.lr_head}, {'params': netC.parameters(), 'lr': args.lr_head}], weight_decay=args.weight_decay)
    total_steps = args.max_epoch * len(loaders['source_tr'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    best_acc = -1.0
    best_netF = None
    best_netB = None
    best_netC = None
    for epoch in range(1, args.max_epoch + 1):
        netF.train()
        netB.train()
        netC.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        for inputs, labels in loaders['source_tr']:
            if inputs.size(0) <= 1 and args.classifier == 'bn':
                continue
            inputs = inputs.cuda(non_blocking=True)
            labels = labels.long().cuda(non_blocking=True)
            features = netF(inputs)
            features = netB(features)
            logits = netC(features)
            loss = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(list(netF.parameters()) + list(netB.parameters()) + list(netC.parameters()), args.grad_clip)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * labels.size(0)
            running_correct += (logits.argmax(1) == labels).sum().item()
            running_total += labels.size(0)
        source_acc = cal_acc(loaders['source_te'], netF, netB, netC)
        train_loss = running_loss / max(running_total, 1)
        train_acc = 100.0 * running_correct / max(running_total, 1)
        log_str = 'Task {} | Epoch {}/{} | loss={:.4f} | train_acc={:.2f}% | source_acc={:.2f}%'.format(args.dset, epoch, args.max_epoch, train_loss, train_acc, source_acc * 100.0)
        print(log_str)
        args.out_file.write(log_str + '\n')
        args.out_file.flush()
        if source_acc >= best_acc:
            best_acc = source_acc
            best_netF = {k: v.detach().cpu().clone() for k, v in netF.state_dict().items()}
            best_netB = {k: v.detach().cpu().clone() for k, v in netB.state_dict().items()}
            best_netC = {k: v.detach().cpu().clone() for k, v in netC.state_dict().items()}
    if best_netF is None or best_netB is None or best_netC is None:
        raise RuntimeError('No source checkpoint was produced.')
    path_F = osp.join(args.output_dir, 'source_F.pt')
    path_B = osp.join(args.output_dir, 'source_B.pt')
    path_C = osp.join(args.output_dir, 'source_C.pt')
    torch.save(best_netF, path_F)
    torch.save(best_netB, path_B)
    torch.save(best_netC, path_C)
    netF.load_state_dict(best_netF)
    netB.load_state_dict(best_netB)
    netC.load_state_dict(best_netC)
    target_acc = cal_acc(loaders['test'], netF, netB, netC)
    log_str = 'Task {} | source-only target Accuracy = {:.2f}%'.format(args.dset, target_acc * 100.0)
    print(log_str)
    args.out_file.write(log_str + '\n')
    args.out_file.flush()
    print('Saved source checkpoints:')

def same_source_tasks(dset):
    domains = ['a', 'c', 'p', 'r']
    source = dset.split('2')[0].lower()
    if source not in domains:
        raise ValueError('Invalid source domain: ' + source)
    return [source + '2' + target for target in domains if target != source]

def copy_source_to_same_source_tasks(args):
    src_F = osp.join(args.output_dir, 'source_F.pt')
    src_B = osp.join(args.output_dir, 'source_B.pt')
    src_C = osp.join(args.output_dir, 'source_C.pt')
    for task_name in same_source_tasks(args.dset):
        task_dir = osp.join(args.output, task_name)
        os.makedirs(task_dir, exist_ok=True)
        if osp.abspath(task_dir) == osp.abspath(args.output_dir):
            continue
        shutil.copy2(src_F, osp.join(task_dir, 'source_F.pt'))
        shutil.copy2(src_B, osp.join(task_dir, 'source_B.pt'))
        shutil.copy2(src_C, osp.join(task_dir, 'source_C.pt'))

def parse_args():
    parser = argparse.ArgumentParser('Office-Home DINOv2 ViT-B/14 @224 source pretraining')
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--dset', type=str, default='a2c', choices=['a2c', 'a2p', 'a2r', 'c2a', 'c2p', 'c2r', 'p2a', 'p2c', 'p2r', 'r2a', 'r2c', 'r2p'])
    parser.add_argument('--data_dir', type=str, default='./data/office-home')
    parser.add_argument('--output', type=str, default='./output')
    parser.add_argument('--backbone', type=str, default='vit_base_patch14_dinov2.lvd142m')
    parser.add_argument('--pretrained_path', type=str, default='./pretrained/model.safetensors')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--max_epoch', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--worker', type=int, default=8)
    parser.add_argument('--class_num', type=int, default=65)
    parser.add_argument('--bottleneck', type=int, default=256)
    parser.add_argument('--classifier', type=str, default='bn', choices=['ori', 'bn'])
    parser.add_argument('--layer', type=str, default='wn', choices=['linear', 'wn'])
    parser.add_argument('--lr_backbone', type=float, default=1e-05)
    parser.add_argument('--lr_head', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2020)
    return parser.parse_args()
if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.output_dir = osp.join(args.output, args.dset)
    os.makedirs(args.output_dir, exist_ok=True)
    source_F = osp.join(args.output_dir, 'source_F.pt')
    source_B = osp.join(args.output_dir, 'source_B.pt')
    source_C = osp.join(args.output_dir, 'source_C.pt')
    checkpoints_exist = osp.isfile(source_F) and osp.isfile(source_B) and osp.isfile(source_C)
    if not checkpoints_exist:
        args.out_file = open(osp.join(args.output_dir, 'source_only.txt'), 'w')
        train_source(args)
        args.out_file.close()
    else:
        print('Source F/B/C model already exists, skip training:')
    copy_source_to_same_source_tasks(args)
