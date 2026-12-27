import argparse, os, torch
from torch.utils.data import DataLoader
from datasets import CervixDataset, build_transforms
from models import build_model
from engine.evaluator import evaluate
from utils.misc import seed_worker, set_seed


def main():
    p = argparse.ArgumentParser('Evaluate CervixMT-MoE on held-out test set')
    p.add_argument('--data-root', required=True)
    p.add_argument('--test-split', default='test')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--pretrained-path', default='')
    p.add_argument('--num-experts', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', default='./test_results')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(); set_seed(args.seed)
    device = torch.device(args.device if args.device.startswith('cuda') and torch.cuda.is_available() else 'cpu')
    ds = CervixDataset(os.path.join(args.data_root, args.test_split), build_transforms(False))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == 'cuda', worker_init_fn=seed_worker)
    model = build_model(args.num_experts, args.pretrained_path or None).to(device)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt.get('ema_state_dict', ckpt.get('state_dict', ckpt)))
    state = {k.replace('_orig_mod.', '', 1) if k.startswith('_orig_mod.') else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    os.makedirs(args.output, exist_ok=True)
    metrics = evaluate(model, loader, device, args.output, 'test')
    print('\n=== Five-class ===')
    for k, v in metrics['five_class'].items():
        if k != 'classification_report': print(f'{k}: {v}')
    print('\n=== Three-class ===')
    for k, v in metrics['three_class'].items():
        if k != 'classification_report': print(f'{k}: {v}')
    print(f"\nSaved test outputs to: {args.output}")

if __name__ == '__main__': main()
