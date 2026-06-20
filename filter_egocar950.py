#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
완성된 AI_heatmaps(전체 1962클립)에서 팀 기준에 맞는 950클립만 추려 모음.
  criterion 1: ego-car 관련 사고 = DADA 카테고리 1~18
  criterion 2: 클립수 >= 10 인 카테고리만
  => 13개 카테고리 {1,3,4,5,6,7,8,9,10,11,12,14,18}, 950 클립

결과: AI_heatmaps_egocar950/<cat>_<clip>  (심볼릭 링크 — 디스크 추가소모 거의 0)
      + manifest.csv (cat, clip, n_overlay_frames, situation)
"""
import os, glob, csv, collections, sys

BASE = "/root/Workspace_Lecture/Human_performance"
SRC  = f"{BASE}/AI_heatmaps"
DST  = f"{BASE}/AI_heatmaps_egocar950"
KEEP_CATS = {1,3,4,5,6,7,8,9,10,11,12,14,18}

# DADA category(=text sheet scenario) 번호 -> 대표 설명
SITU = {
 1:"a vehicle/ego-car turns left across path at non-signalized junctions",
 3:"a vehicle/ego-car turns right across path at signalized junctions",
 4:"a vehicle/ego-car turns right across path at non-signalized junctions",
 5:"a vehicle/ego-car goes straight crossing paths at non-signalized junctions",
 6:"a vehicle/ego-car goes straight at signalized junctions",
 7:"a vehicle/ego-car is out of control",
 8:"a vehicle changes lanes / ego-car changes lanes (same direction)",
 9:"a vehicle/ego-car turns on a road (same direction)",
 10:"a vehicle/ego-car turns on a road (opposite direction)",
 11:"a vehicle/ego-car turns around at non-signalized junctions",
 12:"a vehicle/ego-car accelerates to turn on a road",
 14:"a vehicle/pedestrian/motorbike/cyclist/ego-car runs red light",
 18:"a vehicle/ego-car backs up into another vehicle",
}

def main(copy=False):
    import shutil
    os.makedirs(DST, exist_ok=True)
    clip_dirs = sorted(glob.glob(f"{SRC}/*_*"))
    by_cat = collections.Counter()
    rows = []; linked = 0
    for d in clip_dirs:
        name = os.path.basename(d)               # "<cat>_<clip>"
        if "_" not in name: continue
        cat_s, clip_s = name.split("_", 1)
        try: cat = int(cat_s)
        except ValueError: continue
        if cat not in KEEP_CATS: continue
        # heatmap 완료된 클립만 (MEAN_saliency.npy 존재)
        if not os.path.exists(os.path.join(d, "MEAN_saliency.npy")):
            print(f"  [warn] 아직 미완료: {name}"); continue
        link = os.path.join(DST, name)
        if os.path.lexists(link): os.remove(link) if os.path.islink(link) else None
        if copy:
            if not os.path.exists(link): shutil.copytree(d, link)
        else:
            if not os.path.lexists(link): os.symlink(d, link)
        nfr = len(glob.glob(os.path.join(d, "overlay", "*.jpg")))
        rows.append((cat, clip_s, nfr, SITU.get(cat, "")))
        by_cat[cat] += 1; linked += 1

    rows.sort(key=lambda r:(r[0], r[1]))
    with open(os.path.join(DST, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["category","clip","n_overlay_frames","situation"])
        w.writerows(rows)

    print(f"\n[done] {linked} clips -> {DST}  ({'copied' if copy else 'symlinked'})")
    print(f"  카테고리 수: {len(by_cat)}  | 클립 합계: {sum(by_cat.values())}")
    print("  카테고리별:", {c: by_cat[c] for c in sorted(by_cat)})
    if sum(by_cat.values()) == 950 and len(by_cat) == 13:
        print("  ✅ 13개 카테고리 / 950 클립 — 기준과 일치")
    else:
        print("  ⚠ 기준(13/950)과 다름 — heatmap 미완료 클립이 있을 수 있음")

if __name__ == "__main__":
    main(copy=("--copy" in sys.argv))
