#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TASED-Net (ICCV'19, 일반 비디오 saliency, S3D 3D-CNN)로 ego-car 950 클립 AI-saliency 생성.
SalM²/UNISAL와 동일 950 클립·동일 출력 구조.

입력: 각 프레임 i 에 대해 [i-31..i] 32프레임 윈도우(앞쪽은 첫프레임 패딩) → 프레임 i saliency.
출력: AI_heatmaps_tased/<cat>_<clip>/ {overlay/, saliency/, MEAN_*}
"""
import os, sys, glob, time
import numpy as np, cv2, torch
from scipy.ndimage import gaussian_filter

BASE = "/root/Workspace_Lecture/Human_performance"
TAS  = f"{BASE}/TASED"
EXT  = f"{BASE}/DADA2000_extracted/DADA2000"
OUT  = f"{BASE}/AI_heatmaps_tased"
WEIGHT = f"{TAS}/TASED_updated.pt"
KEEP_CATS = {1,3,4,5,6,7,8,9,10,11,12,14,18}
T = 32; BATCH = 8; IN_W, IN_H = 384, 224

sys.path.insert(0, TAS)
from model import TASED_v2

def load_model():
    m = TASED_v2(); md = m.state_dict()
    wd = torch.load(WEIGHT, map_location='cpu'); n=0
    for name, p in wd.items():
        name = '.'.join(name.split('.')[1:]) if 'module' in name else name
        if name in md and p.size()==md[name].size(): md[name].copy_(p); n+=1
    print(f"[ok] TASED weights loaded ({n}/{len(md)})")
    return m.cuda().eval()

def to_clip_tensor(frames_np):
    """frames_np: list of T개 (H,W,3) RGB uint8 -> [1,3,T,H,W] 정규화 텐서"""
    snip = np.concatenate(frames_np, axis=-1)                       # H,W,3T
    t = torch.from_numpy(snip).permute(2,0,1).contiguous().float()  # 3T,H,W
    t = t.mul_(2.).sub_(255).div(255)
    return t.view(1,-1,3,IN_H,IN_W).permute(0,2,1,3,4)              # 1,3,T,H,W

def overlay(bgr, sal_u8, alpha=0.5):
    hm = cv2.applyColorMap(sal_u8, cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1-alpha, hm, alpha, 0)

@torch.no_grad()
def process_clip(model, src_imgs, od):
    files = sorted(glob.glob(os.path.join(src_imgs, "*.png")))
    if not files: return 0
    N = len(files)
    # 리사이즈된 RGB 프레임 미리 로드
    rgb = []
    orig = []
    for f in files:
        im = cv2.imread(f)
        orig.append(im)
        rgb.append(cv2.resize(im, (IN_W, IN_H))[..., ::-1].copy())   # BGR->RGB
    ov_dir = os.path.join(od, "overlay"); gr_dir = os.path.join(od, "saliency")
    os.makedirs(ov_dir, exist_ok=True); os.makedirs(gr_dir, exist_ok=True)
    acc=None; first=None
    # 배치로 윈도우 처리
    idxs = list(range(N))
    for b0 in range(0, N, BATCH):
        batch_idx = idxs[b0:b0+BATCH]
        clips = []
        for i in batch_idx:
            win = [rgb[max(0, i-T+1+j)] if (i-T+1+j) >= 0 else rgb[0] for j in range(T)]
            clips.append(to_clip_tensor(win))
        x = torch.cat(clips, 0).cuda()                  # [B,3,T,H,W]
        sm = model(x).cpu().numpy()                     # [B,H,W]
        if sm.ndim == 2: sm = sm[None]
        for bi, i in enumerate(batch_idx):
            s = gaussian_filter(sm[bi], sigma=7)
            s = s / (s.max() + 1e-8)
            H, W = orig[i].shape[:2]
            s_full = cv2.resize(s.astype('float32'), (W, H))
            s_full = (s_full - s_full.min()) / (s_full.max() - s_full.min() + 1e-8)
            base = os.path.splitext(os.path.basename(files[i]))[0]
            cv2.imwrite(os.path.join(gr_dir, base+".png"), (s_full*255).astype('uint8'))
            cv2.imwrite(os.path.join(ov_dir, base+".jpg"), overlay(orig[i], (s_full*255).astype('uint8')))
            ss = cv2.resize(s_full, (256,256)); acc = ss if acc is None else acc+ss
            if first is None: first = cv2.resize(orig[i], (256,256))
    if acc is not None:
        m = acc / N; m = (m-m.min())/(m.max()-m.min()+1e-8)
        cv2.imwrite(os.path.join(od,"MEAN_overlay.jpg"), overlay(first,(cv2.resize(m,(256,256))*255).astype('uint8')))
        cv2.imwrite(os.path.join(od,"MEAN_saliency.png"), (m*255).astype('uint8'))
        np.save(os.path.join(od,"MEAN_saliency.npy"), m)
    return N

def main():
    model = load_model()
    clips=[]
    for cat in sorted(KEEP_CATS):
        for c in sorted(glob.glob(f"{EXT}/{cat}/*")):
            if os.path.isdir(os.path.join(c,"images")):
                clips.append((cat, os.path.basename(c), os.path.join(c,"images")))
    print(f"[info] {len(clips)} ego-car clips")
    t0=time.time(); done=0; skip=0; tot=0
    for k,(cat,clip,src) in enumerate(clips):
        od=os.path.join(OUT, f"{cat}_{clip}")
        if os.path.exists(os.path.join(od,"MEAN_saliency.npy")): skip+=1; continue
        os.makedirs(od, exist_ok=True)
        n=process_clip(model, src, od); done+=1; tot+=n
        if done%10==0 or k==len(clips)-1:
            print(f"  [{k+1}/{len(clips)}] {cat}/{clip}: {n}f (done {done}, {tot}f, {time.time()-t0:.0f}s)")
    print(f"[done] {done} clips ({skip} skipped), {tot} frames -> {OUT} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
