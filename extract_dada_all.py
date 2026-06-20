#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DADA-2000 전체 클립의 images/ 프레임을 추출 (재조립본 없이 6개 분할 조각을 '가상 연결'로 직접 읽음).
이미 추출된 파일은 자동 skip → 앞서 한 99개 클립은 건너뜀.

분할 ZIP의 CD 엔트리 오프셋은 '디스크별 상대값+디스크번호'이므로 disk_start[disk]+rel 로 절대오프셋 복원.
"""
import struct, zlib, os, sys, time

RAW = "/root/Workspace_Lecture/Human_performance/DADA2000_raw"
OUT = "/root/Workspace_Lecture/Human_performance/DADA2000_extracted"
PART = 21367462297; LASTZIP = 18518305241
PARTS = [f"{RAW}/DADA2000.z0{i}" for i in range(1,6)] + [f"{RAW}/DADA2000.zip"]
SIZES = [PART]*5 + [LASTZIP]
CD_ABS  = 124873157033          # central directory 절대 시작 (검증됨)
Z64_ABS = 125355616628          # zip64 EOCD 절대 시작 (= CD 끝)
DISK_START = [0, PART, 2*PART, 3*PART, 4*PART, 5*PART]

class VFile:
    """6개 조각을 하나의 연속 파일처럼 읽는 가상 리더 (조각 경계 넘는 read 지원)."""
    def __init__(self, paths, sizes):
        self.fs = [open(p, "rb") for p in paths]
        self.sizes = sizes
        self.starts = [sum(sizes[:i]) for i in range(len(sizes))]
    def read(self, off, n):
        out = bytearray()
        while n > 0:
            i = 0
            while i+1 < len(self.starts) and self.starts[i+1] <= off: i += 1
            local = off - self.starts[i]
            take = min(n, self.sizes[i] - local)
            if take <= 0: break
            self.fs[i].seek(local)
            chunk = self.fs[i].read(take)
            if not chunk: break
            out += chunk; off += len(chunk); n -= len(chunk)
        return bytes(out)

def run(want_substr="/images/", want_ext=('.png','.jpg','.jpeg')):
    vf = VFile(PARTS, SIZES)
    cd = vf.read(CD_ABS, Z64_ABS - CD_ABS)      # CD 전체(~482MB)
    n = len(cd); i = 0
    scanned = extracted = skipped = 0; t0 = time.time()
    while i + 46 <= n and cd[i:i+4] == b'PK\x01\x02':
        (sig,vm,vn,flags,method,mt,md,crc,csize,usize,fnlen,eflen,cmlen,
         disk_no,iattr,eattr,rel_off) = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, i)
        name = cd[i+46:i+46+fnlen].decode('utf-8','replace')
        extra = cd[i+46+fnlen:i+46+fnlen+eflen]
        i_next = i + 46 + fnlen + eflen + cmlen
        scanned += 1
        if name.endswith('/') or want_substr not in name or not name.lower().endswith(want_ext):
            i = i_next; continue
        op = os.path.join(OUT, name)
        if os.path.exists(op):                  # 이미 추출됨 → skip (앞서 한 99개 등)
            skipped += 1; i = i_next; continue
        # zip64 extra
        real_csize, real_off, real_disk = csize, rel_off, disk_no
        j = 0
        while j + 4 <= len(extra):
            hid, dsz = struct.unpack_from("<HH", extra, j); j += 4
            if hid == 0x0001:
                k = j
                if usize  == 0xFFFFFFFF: k += 8
                if csize  == 0xFFFFFFFF: real_csize = struct.unpack_from("<Q", extra, k)[0]; k += 8
                if rel_off== 0xFFFFFFFF: real_off   = struct.unpack_from("<Q", extra, k)[0]; k += 8
                if disk_no== 0xFFFF:     real_disk  = struct.unpack_from("<I", extra, k)[0]; k += 4
            j += dsz
        abs_off = DISK_START[real_disk] + real_off
        lh = vf.read(abs_off, 30)
        if lh[:4] != b'PK\x03\x04': i = i_next; continue
        l_fn, l_ef = struct.unpack_from("<HH", lh, 26)
        comp = vf.read(abs_off + 30 + l_fn + l_ef, real_csize)
        data = comp if method == 0 else (zlib.decompress(comp, -15) if method == 8 else None)
        if data is None: i = i_next; continue
        os.makedirs(os.path.dirname(op), exist_ok=True)
        with open(op, "wb") as g: g.write(data)
        extracted += 1
        if extracted % 5000 == 0:
            print(f"  ...{extracted} extracted, {skipped} skipped ({time.time()-t0:.0f}s)")
        i = i_next
    print(f"[done] scanned {scanned} CD entries | extracted {extracted} | skipped {skipped} | {time.time()-t0:.0f}s")

if __name__ == "__main__":
    run()
