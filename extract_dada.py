#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DADA-2000 분할 ZIP(cat 연결본) 전용 추출기.
Info-ZIP `zip -s` 분할은 CD 엔트리 오프셋이 '디스크별 상대값 + 디스크번호'라,
cat으로 합친 단일 파일에서는 disk_start[disk]+rel_off 로 절대 오프셋을 복원해야 한다.
표준 unzip/zipfile은 이를 처리 못 하므로 CD를 직접 파싱해 원하는 엔트리만 추출한다.
"""
import struct, zlib, os, sys, time

ZIP = "/root/Workspace_Lecture/Human_performance/DADA2000_raw/DADA2000_full.zip"
OUT = "/root/Workspace_Lecture/Human_performance/DADA2000_extracted"
CD_ABS = 124873157033          # 검증된 central directory 절대 시작 (PK\x01\x02)
Z64_ABS = 125355616628         # Zip64 EOCD 절대 시작 (CD의 끝)
PART = 21367462297             # z01~z05 각 크기
LASTZIP = 18518305241          # DADA2000.zip 크기
DISK_START = [0, PART, 2*PART, 3*PART, 4*PART, 5*PART]  # 각 디스크의 누적 시작 바이트

def load_wanted(clip_list_file):
    """선택된 클립들의 images/ + maps/ 경로 prefix 집합."""
    pref = []
    with open(clip_list_file) as f:
        for line in f:
            c = line.strip()
            if not c: continue
            c = c.rstrip('/')
            pref.append(c + "/images/")
            pref.append(c + "/maps/")
    return tuple(pref)

def parse_cd_and_extract(wanted_prefixes, want_ext=('.png','.jpg','.jpeg')):
    f = open(ZIP, "rb")
    f.seek(CD_ABS)
    cd = f.read(Z64_ABS - CD_ABS)          # 중앙 디렉터리 전체 (~482MB) 메모리 로드
    n = len(cd); i = 0; total=0; extracted=0; t0=time.time()
    while i + 46 <= n and cd[i:i+4] == b'PK\x01\x02':
        (sig, vmade, vneed, flags, method, mtime, mdate, crc,
         csize, usize, fnlen, eflen, cmlen, disk_no, iattr, eattr,
         rel_off) = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, i)
        name = cd[i+46:i+46+fnlen].decode('utf-8', 'replace')
        extra = cd[i+46+fnlen : i+46+fnlen+eflen]
        total += 1
        i_next = i + 46 + fnlen + eflen + cmlen

        # 관심 엔트리만 (디렉터리/타 폴더 skip) — 비용 절감 위해 먼저 필터
        if name.endswith('/') or not name.lower().endswith(want_ext) \
           or not any(name.startswith(p) for p in wanted_prefixes):
            i = i_next; continue

        # Zip64 extra 파싱 (0xFFFF.. 인 필드만 순서대로 등장)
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

        # 로컬 헤더 읽어 데이터 시작점 계산
        f.seek(abs_off); lh = f.read(30)
        if lh[:4] != b'PK\x03\x04':
            print(f"  [warn] bad local header @ {abs_off} for {name}"); i = i_next; continue
        l_fnlen, l_eflen = struct.unpack_from("<HH", lh, 26)
        data_off = abs_off + 30 + l_fnlen + l_eflen
        f.seek(data_off); comp = f.read(real_csize)
        if method == 0:
            data = comp
        elif method == 8:
            data = zlib.decompress(comp, -15)
        else:
            print(f"  [warn] unsupported method {method} for {name}"); i = i_next; continue

        op = os.path.join(OUT, name)
        os.makedirs(os.path.dirname(op), exist_ok=True)
        with open(op, "wb") as g: g.write(data)
        extracted += 1
        if extracted % 2000 == 0:
            print(f"  ...{extracted} files extracted ({time.time()-t0:.0f}s)")
        i = i_next
    f.close()
    print(f"[done] scanned {total} CD entries, extracted {extracted} files in {time.time()-t0:.0f}s -> {OUT}")

if __name__ == "__main__":
    clip_list = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sel100.txt"
    wp = load_wanted(clip_list)
    print(f"[info] {len(wp)} wanted prefixes (images+maps) from {clip_list}")
    parse_cd_and_extract(wp)
