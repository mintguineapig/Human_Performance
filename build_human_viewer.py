#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
950 ego-car 클립마다 [원본 사진 | 사람 attention 오버레이] 움짤(GIF) + HTML 갤러리 생성.
사람 attention map(maps/)은 분할 압축본에서 직접 읽음(대량 추출 불필요).
원본 프레임은 DADA2000_extracted/.../images/ 사용.
브라우저에서 viewer_human/index.html 열면 카테고리별로 클립을 육안 확인 가능.
"""
import os, sys, glob, struct, zlib, json, time
import numpy as np, cv2, imageio.v2 as imageio

BASE="/root/Workspace_Lecture/Human_performance"
EXT=f"{BASE}/DADA2000_extracted/DADA2000"
SALM2=f"{BASE}/AI_heatmaps_egocar950"      # SalM² saliency (saliency/<frame>.png)
OUT=f"{BASE}/viewer_human"; SPDIR=f"{OUT}/sprites"
KEEP={1,3,4,5,6,7,8,9,10,11,12,14,18}
N_SAMPLE=24; W=380
FW=W*3+8; FH=round(W*660/1584)   # 패널 3개+구분선, DADA 프레임 660x1584 고정 -> 158
SITU={1:"a vehicle turns left across path (non-signalized)",3:"a vehicle turns right across path (signalized)",
 4:"a vehicle turns right across path (non-signalized)",5:"a vehicle goes straight crossing paths (non-signalized)",
 6:"a vehicle goes straight (signalized)",7:"a vehicle is out of control",8:"a vehicle changes lanes (same dir)",
 9:"a vehicle turns on a road (same dir)",10:"a vehicle turns on a road (opposite dir)",
 11:"a vehicle turns around (non-signalized)",12:"a vehicle accelerates to turn",14:"a vehicle runs red light",
 18:"a vehicle backs up into another vehicle"}

sys.path.insert(0,BASE)
from extract_dada_all import VFile, PARTS, SIZES, CD_ABS, Z64_ABS, DISK_START

def build_map_index(cd):
    """maps/ 엔트리 -> (abs_off, csize, method) (13개 ego-car 카테고리만)"""
    idx={}; n=len(cd); i=0
    while i+46<=n and cd[i:i+4]==b'PK\x01\x02':
        (sig,vm,vn,fl,method,mt,md,crc,csize,usize,fnlen,eflen,cmlen,dno,ia,ea,rel)=struct.unpack_from("<IHHHHHHIIIHHHHHII",cd,i)
        name=cd[i+46:i+46+fnlen].decode('utf-8','replace'); extra=cd[i+46+fnlen:i+46+fnlen+eflen]
        i+=46+fnlen+eflen+cmlen
        if "/maps/" not in name or not name.endswith(".png"): continue
        parts=name.split('/')
        if len(parts)<4: continue
        try: cat=int(parts[1])
        except: continue
        if cat not in KEEP: continue
        rc,ro,rd=csize,rel,dno; j=0
        while j+4<=len(extra):
            hid,dsz=struct.unpack_from("<HH",extra,j);j+=4
            if hid==1:
                k=j
                if usize==0xFFFFFFFF:k+=8
                if csize==0xFFFFFFFF:rc=struct.unpack_from("<Q",extra,k)[0];k+=8
                if rel==0xFFFFFFFF:ro=struct.unpack_from("<Q",extra,k)[0];k+=8
                if dno==0xFFFF:rd=struct.unpack_from("<I",extra,k)[0];k+=4
            j+=dsz
        idx[name]=(DISK_START[rd]+ro, rc, method)
    return idx

def read_map(vf, ent):
    off,csize,method=ent
    lh=vf.read(off,30); lfn,lef=struct.unpack_from("<HH",lh,26)
    data=vf.read(off+30+lfn+lef,csize)
    data=data if method==0 else zlib.decompress(data,-15)
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return im

def overlay(bgr, gray, alpha=0.5):
    if gray.shape[:2]!=bgr.shape[:2]:
        gray=cv2.resize(gray,(bgr.shape[1],bgr.shape[0]))
    g=cv2.normalize(gray,None,0,255,cv2.NORM_MINMAX).astype('uint8')
    hm=cv2.applyColorMap(g,cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr,1-alpha,hm,alpha,0)

def label(img, text):
    out=img.copy()
    cv2.rectangle(out,(0,0),(img.shape[1],20),(0,0,0),-1)
    cv2.putText(out,text,(6,15),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1,cv2.LINE_AA)
    return out

def main():
    os.makedirs(SPDIR,exist_ok=True)
    vf=VFile(PARTS,SIZES); cd=vf.read(CD_ABS,Z64_ABS-CD_ABS)
    print("[info] CD 파싱, maps 인덱싱..."); midx=build_map_index(cd)
    print(f"[info] maps 엔트리: {len(midx)}")
    clips=[]
    for cat in sorted(KEEP):
        for c in sorted(glob.glob(f"{EXT}/{cat}/*")):
            if os.path.isdir(f"{c}/images"): clips.append((cat, os.path.basename(c)))
    print(f"[info] {len(clips)} clips")
    # clips.json 먼저 작성 (스프라이트 채워지는 동안에도 HTML 동작). 프레임 dims 고정(FW x FH)
    meta=[]
    for cat,clip in clips:
        nfr=len(glob.glob(f"{EXT}/{cat}/{clip}/images/*.png"))
        meta.append({"cat":cat,"clip":clip,"n_frames":nfr,"situation":SITU.get(cat,""),
                     "sprite":f"sprites/{cat}_{clip}.jpg","nf":min(N_SAMPLE,nfr) if nfr else 0})
    json.dump({"fw":FW,"fh":FH,"clips":meta}, open(f"{OUT}/clips.json","w"))
    print(f"[info] clips.json 작성 ({len(meta)})  panel {FW}x{FH}")
    t0=time.time(); done=0
    for k,(cat,clip) in enumerate(clips):
        sprite=f"{SPDIR}/{cat}_{clip}.jpg"
        nfr=next(m["n_frames"] for m in meta if m["cat"]==cat and m["clip"]==clip)
        if os.path.exists(sprite) or nfr==0:
            if nfr: done+=1
            continue
        frames=sorted(glob.glob(f"{EXT}/{cat}/{clip}/images/*.png"))
        sel=[frames[int(round(x))] for x in np.linspace(0,nfr-1,min(N_SAMPLE,nfr))]
        panels=[]
        for fp in sel:
            base=os.path.basename(fp)
            orig=cv2.imread(fp)
            if orig is None: continue
            orig_r=cv2.resize(orig,(W,FH))
            mp=midx.get(f"DADA2000/{cat}/{clip}/maps/{base}")
            human=overlay(orig_r, read_map(vf,mp)) if mp is not None else orig_r.copy()
            sp=f"{SALM2}/{cat}_{clip}/saliency/{os.path.splitext(base)[0]}.png"
            salm2=overlay(orig_r, cv2.imread(sp, cv2.IMREAD_GRAYSCALE)) if os.path.exists(sp) else orig_r.copy()
            sep=np.full((FH,4,3),255,np.uint8)
            panels.append(np.hstack([label(orig_r,"original"), sep,
                                     label(human,"human gaze"), sep,
                                     label(salm2,"SalM2 (AI)")]))
        if panels:
            cv2.imwrite(sprite, np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY,85])  # 세로 스택 스프라이트
            done+=1
        if done%50==0: print(f"  [{k+1}/{len(clips)}] {done} sprites ({time.time()-t0:.0f}s)")
    print(f"[done] {done} sprites -> {SPDIR} ({time.time()-t0:.0f}s)")

if __name__=="__main__":
    main()
