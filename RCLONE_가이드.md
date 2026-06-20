# DADA-2000 데이터셋 확보 — rclone 사용법 (할당량 우회)

## 왜 rclone 인가?
DADA-2000은 Google Drive에 **분할 ZIP**(`DADA2000.z01`~`z05` + `DADA2000.zip`, 합계 약 100GB+)으로 올라가 있습니다.
- `gdown`/브라우저 직접 다운로드는 파일이 커서 **"이 파일을 너무 많은 사용자가 다운로드했습니다 (download quota exceeded)"** 오류로 자주 막힙니다.
- `rclone`은 **본인 Google 계정으로 OAuth 인증**해서 접근하므로 공개 링크 할당량 문제를 우회하고, 중단 시 **이어받기(재시작)**가 가능해 대용량에 훨씬 안정적입니다.
- 폴더가 본인 소유/본인 드라이브에 사본으로 있으면(현재 링크가 그렇습니다) 더욱 안정적입니다.

대상 폴더: `https://drive.google.com/drive/folders/1yMvM4Wp4ksdXb-8F4HZ0KJIffvGyB1Io`
폴더 ID: **`1yMvM4Wp4ksdXb-8F4HZ0KJIffvGyB1Io`**

---

## 1. rclone 설치
```bash
# Linux (서버)
curl https://rclone.org/install.sh | sudo bash
# 또는 sudo 없이
mkdir -p ~/bin && cd /tmp && curl -O https://downloads.rclone.org/rclone-current-linux-amd64.zip \
  && unzip -o rclone-current-linux-amd64.zip && cp rclone-*-linux-amd64/rclone ~/bin/ && export PATH=$HOME/bin:$PATH

# macOS:  brew install rclone
# Windows: winget install Rclone.Rclone   (또는 https://rclone.org/downloads/)
rclone version
```

## 2. Google Drive 리모트 설정
### (A) 브라우저가 있는 PC (가장 쉬움)
```bash
rclone config
# n) New remote
# name> gdrive
# Storage> drive          (Google Drive)
# client_id / client_secret> (엔터로 비워도 됨. 단, 속도/할당량 위해 본인 OAuth 클라이언트 권장 — 아래 팁)
# scope> 1                 (full access)  또는 2 (read-only) — 다운로드만 하면 2도 충분
# 나머지 기본값 엔터 → 브라우저 자동 열림 → 본인 Google 계정 로그인/허용
# Configure as team drive?> n
# y) Yes this is OK
```

### (B) 브라우저 없는 원격 서버 (headless)
브라우저 있는 로컬 PC에 rclone을 설치한 뒤:
```bash
# 로컬 PC에서:
rclone authorize "drive"      # 브라우저 인증 후 토큰(JSON 한 줄) 출력됨 → 복사
```
서버에서 `rclone config` 진행 중 `Use auto config?` 에 **n** 을 답하고, 위에서 복사한 토큰을 붙여넣습니다.

> 팁(속도/할당량): 공유 OAuth는 느릴 수 있어, 본인 Google Cloud 프로젝트에서 OAuth client_id/secret을 만들어 넣으면 안정적입니다. (rclone 문서: "Making your own client_id")

## 3. 폴더 내용 확인
```bash
# 폴더 ID로 바로 접근 (공유받은 폴더에 안전)
rclone lsf gdrive: --drive-root-folder-id 1yMvM4Wp4ksdXb-8F4HZ0KJIffvGyB1Io
# 예상 출력: DADA2000.z01 ... z05, DADA2000.zip, dada标注.xlsx
```

## 4. 다운로드 (이어받기/검증 지원)
```bash
mkdir -p ~/DADA2000_raw
rclone copy gdrive: ~/DADA2000_raw \
  --drive-root-folder-id 1yMvM4Wp4ksdXb-8F4HZ0KJIffvGyB1Io \
  --multi-thread-streams 4 --transfers 2 --checkers 8 \
  -P --drive-acknowledge-abuse
# -P: 진행률 표시,  --drive-acknowledge-abuse: '바이러스 검사 불가(대용량)' 경고 우회
# 중단되면 같은 명령 재실행하면 이어받습니다.
```

## 5. (대안) 이미 로컬에 받은 사본을 서버로 올리기
이미 본인 PC에 받아두셨으므로, 가장 빠른 길은 **로컬 → 서버 직접 전송**입니다.
```bash
# 로컬 PC에서 서버로 (rsync, 이어받기 지원)
rsync -avP /경로/DADA2000_raw/  사용자@서버:/root/Workspace_Lecture/Human_performance/DADA2000_raw/
# 또는 scp
scp /경로/DADA2000.* 사용자@서버:/root/Workspace_Lecture/Human_performance/DADA2000_raw/
```

---

## 6. 분할 ZIP 재조립 & 압축 해제
6개 파일(`z01`~`z05` + `zip`)이 **모두** 같은 폴더에 있어야 풀립니다.
```bash
cd ~/DADA2000_raw
sudo apt-get install -y zip        # 'zip' 명령(재조립용)이 없으면 설치
# 분할 zip을 하나로 재조립한 뒤 해제
zip -s 0 DADA2000.zip --out DADA2000_full.zip
unzip -q DADA2000_full.zip -d DADA2000_extracted
# (대안) 7-zip 사용:  7z x DADA2000.zip   (z01~z05 같은 폴더에 있으면 자동 인식)
```

압축 해제 후 폴더 구조를 확인하고, 아래 추론 명령의 `--input` 경로를 RGB 프레임 상위 폴더로 지정하면 됩니다.
(자세한 실행법은 같은 폴더의 `README_AI_heatmap.md` 참고)
