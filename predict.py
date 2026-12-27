import argparse, json
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms as T
from models import build_model
from datasets import CLASS5_NAMES, CLASS3_NAMES


def main():
    p = argparse.ArgumentParser('Single-image/folder inference')
    p.add_argument('--input', required=True, help='Image path or directory')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--pretrained-path', default='')
    p.add_argument('--num-experts', type=int, default=3)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', default='predictions.json')
    a = p.parse_args()
    device = torch.device(a.device if a.device.startswith('cuda') and torch.cuda.is_available() else 'cpu')
    model = build_model(a.num_experts, a.pretrained_path or None).to(device)
    ckpt = torch.load(a.checkpoint, map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt.get('ema_state_dict', ckpt.get('state_dict', ckpt)))
    state = {k.replace('_orig_mod.', '', 1) if k.startswith('_orig_mod.') else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    tfm = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                     T.Normalize((.485,.456,.406),(.229,.224,.225))])
    root = Path(a.input)
    paths = [root] if root.is_file() else sorted(x for x in root.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'})
    results = []
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as im: x = tfm(im.convert('RGB')).unsqueeze(0).to(device)
            logits5, logits3 = model(x, class3_label=None)
            p5, p3 = torch.softmax(logits5,1)[0], torch.softmax(logits3,1)[0]
            results.append({'image':str(path), 'class5':CLASS5_NAMES[int(p5.argmax())],
                'class5_confidence':float(p5.max()), 'class5_probabilities':p5.cpu().tolist(),
                'position':CLASS3_NAMES[int(p3.argmax())], 'position_confidence':float(p3.max()),
                'position_probabilities':p3.cpu().tolist()})
    with open(a.output,'w',encoding='utf-8') as f: json.dump(results,f,ensure_ascii=False,indent=2)
    print(f'Processed {len(results)} image(s); results: {a.output}')

if __name__ == '__main__': main()
