from __future__ import annotations
import argparse, os, math
import torch
from torch.utils.data import DataLoader
from datasets import CervixDataset, build_transforms
from models import build_model
from engine.trainer import Trainer
from utils.misc import set_seed, seed_worker


def get_args():
    p = argparse.ArgumentParser("Train CervixMT-MoE")
    p.add_argument('--config', type=str, default='', help='Optional YAML config file; explicit CLI options override it')
    p.add_argument('--data-root', type=str, default='./data/HMUCervix', help='Root containing train/val/test folders')
    p.add_argument('--pretrained-path', type=str, default='', help='Local Swin-Base pretrained checkpoint; empty means random initialization')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-experts', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--opt', choices=['adamw','lion','sgd'], default='lion')
    p.add_argument('--sched', choices=['cosine','step','plateau'], default='cosine')
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--mixup', type=float, default=0.5)
    p.add_argument('--cutmix', type=float, default=0.5)
    p.add_argument('--color-jitter', type=float, default=0.4)
    p.add_argument('--aa', default='', help='Compatibility argument; not used by the reproduced transform pipeline')
    p.add_argument('--train-interpolation', default='random', choices=['random','bicubic'], help='Compatibility argument; crop transforms determine interpolation')
    p.add_argument('--smoothing', type=float, default=0.1)
    p.add_argument('--drop-path', type=float, default=0.1)
    p.add_argument('--main-loss-weight', type=float, default=0.9)
    p.add_argument('--balance-weight', type=float, default=0.3)
    p.add_argument('--entropy-weight', type=float, default=0.05)
    p.add_argument('--output', default='./cell_classification_output')
    p.add_argument('--experiment', default='cervical_moe_v1')
    p.add_argument('--log-interval', type=int, default=50)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--pin-mem', action='store_true')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--channels-last', action='store_true')
    p.add_argument('--model-ema', action='store_true')
    p.add_argument('--torchcompile', action='store_true')
    p.add_argument('--checkpoint-hist', type=int, default=5, help='Reserved for compatibility; best and last checkpoints are retained')
    p.add_argument('--train-split', default='train')
    p.add_argument('--val-split', default='val')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpoint-hist', type=int, default=5, help='Compatibility argument; best/last checkpoints are retained')
    p.add_argument('--weight-decay', type=float, default=1e-2)
    # Load YAML defaults before parsing the full command so CLI arguments take precedence.
    known, _ = p.parse_known_args()
    if known.config:
        try:
            import yaml
        except ImportError as e:
            raise RuntimeError("--config requires PyYAML; install it with `pip install pyyaml`.") from e
        with open(known.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        aliases = {'optimizer': 'opt', 'scheduler': 'sched'}
        defaults = {aliases.get(k, k): v for k, v in config.items()}
        p.set_defaults(**defaults)
    return p.parse_args()


def build_optimizer(model, args):
    if args.opt == 'lion':
        try:
            from lion_pytorch import Lion
            return Lion(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9,0.99), use_triton=False)
        except ImportError as e:
            raise RuntimeError("--opt lion requires lion-pytorch. Install requirements or use --opt adamw.") from e
    if args.opt == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9,0.999))


def build_scheduler(optimizer, args, steps_per_epoch):
    if args.sched == 'cosine':
        total_steps = max(args.epochs * steps_per_epoch, 1)
        warmup_steps = args.warmup_epochs * steps_per_epoch
        def lr_lambda(step):
            if warmup_steps and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), 'step'
    if args.sched == 'step':
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1), 'epoch'
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=10), 'epoch'


def main():
    args = get_args()
    if args.num_experts != 3:
        print(f"[WARNING] num_experts={args.num_experts}; paper configuration is three experts.")
    set_seed(args.seed)
    device = torch.device(args.device if args.device.startswith('cuda') and torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}; experts: {args.num_experts}")
    train_ds = CervixDataset(os.path.join(args.data_root, args.train_split), build_transforms(True, args.color_jitter))
    val_ds = CervixDataset(os.path.join(args.data_root, args.val_split), build_transforms(False))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=args.pin_mem and device.type == 'cuda', worker_init_fn=seed_worker, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=args.pin_mem and device.type == 'cuda', worker_init_fn=seed_worker, persistent_workers=args.workers > 0)
    model = build_model(args.num_experts, args.pretrained_path or None, pretrained=False, drop_path_rate=args.drop_path).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if args.torchcompile:
        if not hasattr(torch, 'compile'):
            raise RuntimeError('This PyTorch version does not support torch.compile; use PyTorch >= 2.0 or omit --torchcompile.')
        model = torch.compile(model)
    optimizer = build_optimizer(model, args)
    scheduler, interval = build_scheduler(optimizer, args, len(train_loader))
    args.scheduler_interval = interval
    args.scheduler = args.sched
    trainer = Trainer(model, train_loader, val_loader, optimizer, scheduler, args, device)
    trainer.fit()

if __name__ == '__main__':
    main()
