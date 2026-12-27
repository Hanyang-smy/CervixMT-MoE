import json
import torch
import numpy as np
from sklearn.metrics import confusion_matrix
from utils.metrics import compute_metrics
from datasets import CLASS5_NAMES, CLASS3_NAMES


@torch.inference_mode()
def evaluate(model, loader, device, output_dir=None, prefix="evaluation"):
    model.eval()
    probs5_all, labels5_all, probs3_all, labels3_all = [], [], [], []
    paths = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits5, logits3 = model(images, class3_label=None)
        probs5_all.append(torch.softmax(logits5.float(), dim=1).cpu().numpy())
        probs3_all.append(torch.softmax(logits3.float(), dim=1).cpu().numpy())
        labels5_all.append(torch.as_tensor(batch["class_5_label"]).cpu().numpy())
        labels3_all.append(torch.as_tensor(batch["class_3_label"]).cpu().numpy())
        paths.extend(batch.get("image_path", []))
    p5, y5 = np.concatenate(probs5_all), np.concatenate(labels5_all)
    p3, y3 = np.concatenate(probs3_all), np.concatenate(labels3_all)
    result = {
        "five_class": compute_metrics(y5, p5, 5, CLASS5_NAMES),
        "three_class": compute_metrics(y3, p3, 3, CLASS3_NAMES),
        "num_samples": int(len(y5)),
    }
    if output_dir:
        with open(f"{output_dir}/{prefix}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=True)
        np.savez_compressed(f"{output_dir}/{prefix}_predictions.npz",
            probabilities_5class=p5, labels_5class=y5,
            probabilities_3class=p3, labels_3class=y3,
            image_paths=np.asarray(paths, dtype=str))
        np.savetxt(f"{output_dir}/{prefix}_confusion_5class.csv",
                   np.asarray(result["five_class"]["confusion_matrix"]), fmt="%d", delimiter=",")
        np.savetxt(f"{output_dir}/{prefix}_confusion_3class.csv",
                   np.asarray(result["three_class"]["confusion_matrix"]), fmt="%d", delimiter=",")
    return result
