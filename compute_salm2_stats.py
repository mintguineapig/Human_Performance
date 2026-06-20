#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SalM² 결과(950 ego-car 클립)의 클립별 saliency 공간 통계를 팀원 표와 동일 양식으로 산출.

각 클립의 MEAN_saliency.npy (클립 전체 평균 saliency, 256x256, 0~1)를 확률분포 p로 보고 계산:
  좌표는 [0,1] 정규화 (x=열, y=행)
  - centroid_x/y      : 질량중심  Σ p·x , Σ p·y
  - peak_x/y_norm     : 최대값 위치(argmax) 정규화 좌표
  - dist_to_center    : 중심(0.5,0.5)으로부터의 saliency-가중 평균 유클리드 거리  Σ p·||(x,y)-(.5,.5)||
  - center_mass       : 화면 중앙부(|x-.5|<.25 & |y-.5|<.25, 중앙 50%박스) 안의 saliency 질량 비율
  - normalized_entropy: -Σ p·log p / log(N)   (분산도, 0=집중 ~ 1=균일)
출력 컬럼 순서는 팀원 표와 동일.
"""
import os, glob, csv, numpy as np, pandas as pd

BASE = "/root/Workspace_Lecture/Human_performance"
SRC  = f"{BASE}/AI_heatmaps_egocar950"     # 950 ego-car 클립 (SalM²)
EXT  = f"{BASE}/DADA2000_extracted/DADA2000"
OUT  = f"{BASE}/salm2_spatial_stats_950.csv"

# 카테고리(=DADA type) -> situation (text 시트 시나리오, 팀원 표와 동일 기준: 'a vehicle ...')
SITU = {
 1:"a vehicle turns left across path at non-signalized junctions",
 3:"a vehicle turns right across path at signalized junctions",
 4:"a vehicle turns right across path at non-signalized junctions",
 5:"a vehicle goes straight crossing paths at non-signalized junctions",
 6:"a vehicle goes straight at signalized junctions",
 7:"a vehicle is out of control",
 8:"a vehicle changes lanes with the same direction to ego-car/another vehicle",
 9:"a vehicle turns on a road with the same direction to ego-car/another vehicle",
 10:"a vehicle turns on a road with the opposite direction to ego-car/another vehicle",
 11:"a vehicle turns around at non-signalized junctions",
 12:"a vehicle accelerates to turn on a road",
 14:"a vehicle runs red light",
 18:"a vehicle backes up into another vehicle",
}

def stats(p):
    p = p.astype('float64'); s = p.sum()
    if s <= 0: p = np.ones_like(p); s = p.sum()
    p = p / s
    H, W = p.shape
    xs = (np.arange(W) / (W - 1))[None, :]   # 0..1
    ys = (np.arange(H) / (H - 1))[:, None]
    cx = float((p * xs).sum()); cy = float((p * ys).sum())
    pj, pi = np.unravel_index(np.argmax(p), p.shape)  # row, col
    px = pi / (W - 1); py = pj / (H - 1)
    dist = float((p * np.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2)).sum())
    cmask = (np.abs(xs - 0.5) < 0.25) & (np.abs(ys - 0.5) < 0.25)
    center_mass = float((p * cmask).sum())
    pe = p[p > 0]
    norm_ent = float(-(pe * np.log(pe)).sum() / np.log(p.size))
    return center_mass, dist, norm_ent, px, py, cx, cy

rows = []
for d in sorted(glob.glob(f"{SRC}/*_*")):
    name = os.path.basename(d)
    if "_" not in name: continue
    cat_s, clip_s = name.split("_", 1)
    try: cat = int(cat_s)
    except ValueError: continue
    npy = os.path.join(d, "MEAN_saliency.npy")
    if not os.path.exists(npy): continue
    cm, dist, ne, px, py, cx, cy = stats(np.load(npy))
    nfr = len(glob.glob(f"{EXT}/{cat}/{clip_s}/images/*.png"))
    clip_uid = f"DADA2000/{cat}/{clip_s}"          # 명시적 단일 식별자
    rows.append([round(cm,6), round(dist,6), round(ne,6), round(px,6), round(py,6),
                 round(cx,6), round(cy,6), cat, int(clip_s), SITU.get(cat,""), nfr,
                 "SalM2", "DADA-2000", clip_uid])

cols = ["center_mass","dist_to_center","normalized_entropy","peak_x_norm","peak_y_norm",
        "centroid_x","centroid_y","category_id","clip_id","situation","n_frames",
        "model","dataset","clip_uid"]
df = pd.DataFrame(rows, columns=cols).sort_values(["category_id","clip_id"]).reset_index(drop=True)
df.to_csv(OUT, index=False)
print(f"[done] {len(df)} clips -> {OUT}")
print("카테고리별 클립수:", df['category_id'].value_counts().sort_index().to_dict())
print("\n=== 미리보기 (앞 8행) ===")
print(df.head(8).to_string())
