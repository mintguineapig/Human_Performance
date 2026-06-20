#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNISAL(일반 비디오 saliency, ECCV'20)로 ego-car 950 클립의 AI-saliency heatmap 생성.
SalM²(운전 특화)와 같은 950 클립·동일 출력 구조로 비교 가능하게 함.

출력: AI_heatmaps_unisal/<cat>_<clip>/
  ├─ saliency/<frame>.png   (UNISAL grayscale saliency, 원본 해상도)
  ├─ overlay/<frame>.jpg    (원본 위 jet overlay)
  ├─ MEAN_overlay.jpg / MEAN_saliency.{png,npy}
"""
import os, sys, glob, time, shutil
from pathlib import Path
import numpy as np, cv2, torch

BASE = "/root/Workspace_Lecture/Human_performance"
UNI  = f"{BASE}/UNISAL"
EXT  = f"{BASE}/DADA2000_extracted/DADA2000"
OUT  = f"{BASE}/AI_heatmaps_unisal"
KEEP_CATS = {1,3,4,5,6,7,8,9,10,11,12,14,18}

os.environ["TRAIN_DIR"] = f"{UNI}/training_runs"
sys.path.insert(0, UNI)
import unisal

def overlay(bgr, sal, alpha=0.5):
    hm = cv2.applyColorMap(sal, cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1-alpha, hm, alpha, 0)

def main():
    trainer = unisal.train.Trainer.init_from_cfg_dir(Path(os.environ["TRAIN_DIR"])/"pretrained_unisal")
    trainer.model.to("cuda")
    trainer.model.load_best_weights(Path(os.environ["TRAIN_DIR"])/"pretrained_unisal")
    print("[ok] UNISAL pretrained weights loaded")

    clip_dirs = []
    for cat in sorted(KEEP_CATS):
        for clip in sorted(glob.glob(f"{EXT}/{cat}/*")):
            if os.path.isdir(os.path.join(clip, "images")):
                clip_dirs.append((cat, os.path.basename(clip), clip))
    print(f"[info] {len(clip_dirs)} ego-car clips (13 cats)")

    t0 = time.time(); done = 0; skipped = 0; totf = 0
    for k,(cat, clip, src) in enumerate(clip_dirs):
        od = Path(OUT)/f"{cat}_{clip}"
        if (od/"MEAN_saliency.npy").exists():
            skipped += 1; continue
        od.mkdir(parents=True, exist_ok=True)
        # images 심볼릭으로 UNISAL 입력 구성
        img_link = od/"images"
        if img_link.is_symlink() or img_link.exists():
            (img_link.unlink() if img_link.is_symlink() else shutil.rmtree(img_link))
        img_link.symlink_to(os.path.join(src, "images"))
        # UNISAL 추론 → od/saliency/*.png (grayscale)
        trainer.generate_predictions_from_path(od, is_video=True, source="DHF1K", load_weights=False)
        # overlay + MEAN 생성
        sal_dir = od/"saliency"; ov_dir = od/"overlay"; ov_dir.mkdir(exist_ok=True)
        acc=None; n=0; first=None
        for sp in sorted(glob.glob(str(sal_dir/"*.png"))):
            base=os.path.basename(sp)
            orig=cv2.imread(os.path.join(src,"images",base))
            s=cv2.imread(sp, cv2.IMREAD_GRAYSCALE)
            if orig is None or s is None: continue
            if s.shape[:2]!=orig.shape[:2]:
                s=cv2.resize(s,(orig.shape[1],orig.shape[0]))
            sn=((s.astype('float32')-s.min())/(s.max()-s.min()+1e-8))
            cv2.imwrite(str(ov_dir/base.replace('.png','.jpg')), overlay(orig,(sn*255).astype('uint8')))
            ss=cv2.resize(sn,(256,256)); acc=ss if acc is None else acc+ss
            if first is None: first=cv2.resize(orig,(256,256))
            n+=1
        if acc is not None and n>0:
            m=acc/n; m=(m-m.min())/(m.max()-m.min()+1e-8)
            cv2.imwrite(str(od/"MEAN_overlay.jpg"), overlay(first,(cv2.resize(m,(256,256))*255).astype('uint8')))
            cv2.imwrite(str(od/"MEAN_saliency.png"), (m*255).astype('uint8'))
            np.save(str(od/"MEAN_saliency.npy"), m)
        img_link.unlink()                 # 입력 심볼릭 정리
        done += 1; totf += n
        if done % 20 == 0 or k == len(clip_dirs)-1:
            print(f"  [{k+1}/{len(clip_dirs)}] {cat}/{clip}: {n} frames (done {done}, {totf} frames, {time.time()-t0:.0f}s)")
    print(f"[done] {done} clips ({skipped} skipped), {totf} frames -> {OUT}  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
