#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DADA-2000 추출본(99개 클립)에 SalM² 추론 → 'AI가 주목한 영역' heatmap 생성.
구조: DADA2000_extracted/DADA2000/<cat>/<clip>/images/*.png

각 클립별 산출물 (AI_heatmaps/<cat>_<clip>/):
  - overlay/<frame>.jpg     : 원본 위 jet heatmap (시각화)
  - saliency/<frame>.png    : grayscale saliency (사람 map과 정량 비교용 - NSS/CC/KLD)
  - MEAN_overlay.jpg        : 클립 전체 평균 AI 주의 분포 (공간 분석용)
  - MEAN_saliency.npy/.png

배치 GPU 추론으로 가속.
"""
import os, sys, glob, time, argparse
import numpy as np, cv2, torch

REPO = "/root/Workspace_Lecture/Human_performance/SaliencyMamba"
sys.path.insert(0, REPO)
from utils.models.SalMM import SalMM

def load_model(weights, device):
    m = SalMM().to(device).eval()
    ck = torch.load(weights, map_location='cpu', weights_only=False)
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    miss, unexp = m.load_state_dict(sd, strict=False)
    real = [k for k in miss if not k.startswith('CrossModelAtt.model')]
    assert not real, f"missing weights: {real[:5]}"
    print(f"[ok] {os.path.basename(weights)} loaded (valid_loss={float(ck.get('valid_loss', float('nan'))):.4f})")
    return m

@torch.no_grad()
def infer_batch(model, bgr_list, size, device):
    """BGR 이미지 리스트 -> 각 원본 크기로 정규화된 saliency(float32) 리스트."""
    inps = []
    for im in bgr_list:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        r = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC).astype('float32') / 255.0
        inps.append(r.transpose(2, 0, 1))
    x = torch.from_numpy(np.ascontiguousarray(np.stack(inps))).to(device)
    sal, _ = model(x)                       # [B,1,h,w]
    sal = sal.squeeze(1).detach().cpu().numpy()
    out = []
    for s, im in zip(sal, bgr_list):
        H, W = im.shape[:2]
        s = cv2.resize(s, (W, H), interpolation=cv2.INTER_CUBIC)
        s = (s - s.min()) / (s.max() - s.min() + 1e-8)
        out.append(s)
    return out

def overlay(bgr, sal, alpha=0.5):
    hm = cv2.applyColorMap((sal * 255).astype('uint8'), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1 - alpha, hm, alpha, 0)

def process_clip(model, img_dir, out_dir, size, device, alpha, batch, stride):
    frames = sorted(glob.glob(os.path.join(img_dir, '*.png')) + glob.glob(os.path.join(img_dir, '*.jpg')))
    if stride > 1: frames = frames[::stride]
    if not frames: return 0
    ov = os.path.join(out_dir, 'overlay'); gr = os.path.join(out_dir, 'saliency')
    os.makedirs(ov, exist_ok=True); os.makedirs(gr, exist_ok=True)
    acc = None; n = 0; first_small = None
    for i in range(0, len(frames), batch):
        chunk = frames[i:i+batch]
        imgs = [cv2.imread(f) for f in chunk]
        ok = [(f, im) for f, im in zip(chunk, imgs) if im is not None]
        if not ok: continue
        sals = infer_batch(model, [im for _, im in ok], size, device)
        for (f, im), s in zip(ok, sals):
            base = os.path.splitext(os.path.basename(f))[0]
            cv2.imwrite(os.path.join(ov, base + '.jpg'), overlay(im, s, alpha))
            cv2.imwrite(os.path.join(gr, base + '.png'), (s * 255).astype('uint8'))
            ssm = cv2.resize(s, size)
            acc = ssm if acc is None else acc + ssm
            if first_small is None: first_small = cv2.resize(im, size)
            n += 1
    if acc is not None:
        mean = acc / n
        mean = (mean - mean.min()) / (mean.max() - mean.min() + 1e-8)
        cv2.imwrite(os.path.join(out_dir, 'MEAN_overlay.jpg'), overlay(first_small, mean, alpha))
        cv2.imwrite(os.path.join(out_dir, 'MEAN_saliency.png'), (mean * 255).astype('uint8'))
        np.save(os.path.join(out_dir, 'MEAN_saliency.npy'), mean)
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/root/Workspace_Lecture/Human_performance/DADA2000_extracted/DADA2000')
    ap.add_argument('--out',  default='/root/Workspace_Lecture/Human_performance/AI_heatmaps')
    ap.add_argument('--weights', default=REPO + '/ckpts_dl/model_best_salmm_BDDA_256x256_incomplete.tar')
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--stride', type=int, default=1, help='프레임 샘플링 간격(1=전체)')
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(int(args.gpu))
    model = load_model(args.weights, device)
    size = (args.size, args.size)

    img_dirs = sorted(glob.glob(os.path.join(args.root, '*', '*', 'images')))
    print(f"[info] {len(img_dirs)} clips, weights={os.path.basename(args.weights)}, stride={args.stride}")
    t0 = time.time(); tot = 0
    skipped = 0
    for k, d in enumerate(img_dirs):
        cat, clip = d.split('/')[-3], d.split('/')[-2]
        od = os.path.join(args.out, f'{cat}_{clip}')
        if os.path.exists(os.path.join(od, 'MEAN_saliency.npy')):   # 이미 완료된 클립 skip
            skipped += 1
            continue
        nf = process_clip(model, d, od, size, device, args.alpha, args.batch, args.stride)
        tot += nf
        print(f"  [{k+1}/{len(img_dirs)}] {cat}/{clip}: {nf} frames  (누적 {tot}, {time.time()-t0:.0f}s)")
    print(f"[done] {tot} frames over {len(img_dirs)-skipped} clips ({skipped} skipped) -> {args.out}  ({time.time()-t0:.0f}s)")

if __name__ == '__main__':
    main()
