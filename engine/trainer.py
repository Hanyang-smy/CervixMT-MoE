from __future__ import annotations
import json, os, random
import numpy as np
import torch
import torch.nn.functional as F
from timm.utils import ModelEmaV2
from .evaluator import evaluate


def _portable_state_dict(module):
    state = module.state_dict()
    # torch.compile wraps the original module under _orig_mod.
    return {k.replace("_orig_mod.", "", 1) if k.startswith("_orig_mod.") else k: v for k, v in state.items()}


class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scheduler, args, device):
        self.model, self.train_loader, self.val_loader = model, train_loader, val_loader
        self.optimizer, self.scheduler, self.args, self.device = optimizer, scheduler, args, device
        self.ema = ModelEmaV2(model, decay=0.999) if args.model_ema else None
        self.use_amp = bool(args.amp and device.type == "cuda")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.out_dir = os.path.join(args.output, args.experiment)
        os.makedirs(self.out_dir, exist_ok=True)
        self.best_acc = -1.0
        self.best_epoch = -1
        self.history = []

    def _mix_batch(self, images, labels5):
        """Apply the original 5-class MixUp/CutMix policy; position labels stay paired
        with each source image as in the submitted training implementation.
        """
        if self.args.mixup <= 0 and self.args.cutmix <= 0:
            return images, labels5, labels5, 1.0, False
        use_mixup = self.args.mixup > 0 and (self.args.cutmix <= 0 or random.random() < 0.5)
        alpha = self.args.mixup if use_mixup else self.args.cutmix
        lam = float(np.random.beta(alpha, alpha))
        index = torch.randperm(images.size(0), device=images.device)
        if use_mixup:
            mixed = lam * images + (1.0 - lam) * images[index]
        else:
            mixed = images.clone()
            h, w = images.shape[-2:]
            cut_ratio = np.sqrt(1.0 - lam)
            cut_w, cut_h = int(w * cut_ratio), int(h * cut_ratio)
            cx, cy = np.random.randint(w), np.random.randint(h)
            x1, x2 = max(cx-cut_w//2, 0), min(cx+cut_w//2, w)
            y1, y2 = max(cy-cut_h//2, 0), min(cy+cut_h//2, h)
            mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
            lam = 1.0 - ((x2-x1)*(y2-y1)/(w*h))
        return mixed, labels5, labels5[index], lam, True

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss, total_correct, total = 0.0, 0, 0
        for step, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device, non_blocking=True)
            labels5 = batch["class_5_label"].to(self.device, dtype=torch.long)
            labels3 = batch["class_3_label"].to(self.device, dtype=torch.long)
            mixed, target_a, target_b, lam, mixed_flag = self._mix_batch(images, labels5)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits5, logits3, gate = self.model(mixed, labels3, return_gate=True)
                if mixed_flag:
                    loss_main = lam * F.cross_entropy(logits5, target_a) + (1-lam) * F.cross_entropy(logits5, target_b)
                else:
                    loss_main = F.cross_entropy(logits5, labels5, label_smoothing=self.args.smoothing)
                loss_pos = F.cross_entropy(logits3, labels3)
                # Keep the loss coefficients from the original training script.
                alpha = self.args.main_loss_weight
                loss_balance = ((gate.mean(dim=0) - 1.0/gate.shape[1]) ** 2).mean()
                entropy = -(gate * torch.log(gate.clamp_min(1e-8))).sum(dim=1).mean()
                loss = alpha * loss_main + (1-alpha) * loss_pos
                loss = loss + self.args.balance_weight * loss_balance - self.args.entropy_weight * entropy
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer); self.scaler.update()
            if self.ema:
                self.ema.update(self.model)
            if self.scheduler and self.args.scheduler_interval == "step":
                self.scheduler.step()
            total_loss += float(loss.detach())
            total_correct += int((logits5.argmax(1) == labels5).sum())
            total += labels5.numel()
            if (step + 1) % self.args.log_interval == 0:
                print(f"Epoch {epoch+1}/{self.args.epochs} step {step+1}/{len(self.train_loader)} "
                      f"loss={total_loss/(step+1):.4f} lr={self.optimizer.param_groups[0]['lr']:.3e}")
        return {"loss": total_loss/max(len(self.train_loader), 1), "accuracy": total_correct/max(total, 1)}

    def save_checkpoint(self, epoch, val_metrics, is_best=False):
        model_to_save = self.ema.module if self.ema else self.model
        state = {
            "epoch": epoch + 1, "model_state_dict": _portable_state_dict(model_to_save),
            "raw_model_state_dict": _portable_state_dict(self.model),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "best_val_accuracy": self.best_acc, "args": vars(self.args),
            "num_experts": self.args.num_experts, "history": self.history,
        }
        torch.save(state, os.path.join(self.out_dir, "last_checkpoint.pth"))
        if is_best:
            torch.save(state, os.path.join(self.out_dir, "best_model.pth"))

    def fit(self):
        no_improve = 0
        for epoch in range(self.args.epochs):
            train_metrics = self.train_one_epoch(epoch)
            eval_model = self.ema.module if self.ema else self.model
            val_result = evaluate(eval_model, self.val_loader, self.device)
            val_acc = val_result["five_class"]["accuracy"]
            row = {"epoch": epoch+1, "train": train_metrics, "validation": val_result}
            self.history.append(row)
            if self.scheduler and self.args.scheduler_interval == "epoch":
                self.scheduler.step(val_acc if self.args.scheduler == "plateau" else None) if self.args.scheduler == "plateau" else self.scheduler.step()
            print(f"Epoch {epoch+1}: train_loss={train_metrics['loss']:.4f}, "
                  f"train_acc={train_metrics['accuracy']:.4f}, val_acc={val_acc:.4f}, "
                  f"val_macroF1={val_result['five_class']['f1_macro']:.4f}, "
                  f"val_macroAUC={val_result['five_class']['auc_macro_ovr']:.4f}")
            is_best = val_acc > self.best_acc
            if is_best:
                self.best_acc, self.best_epoch = val_acc, epoch
                no_improve = 0
            else:
                no_improve += 1
            self.save_checkpoint(epoch, val_result, is_best)
            with open(os.path.join(self.out_dir, "history.json"), "w", encoding="utf-8") as f:
                json.dump(self.history, f, ensure_ascii=False, indent=2, allow_nan=True)
            if no_improve >= self.args.patience:
                print(f"Early stopping at epoch {epoch+1}; best epoch={self.best_epoch+1}")
                break
        print(f"Training finished. Best validation accuracy={self.best_acc:.4f} at epoch {self.best_epoch+1}.")
