# AI Saliency Heatmap on DADA-2000 (수행명세서 [1.2] 구현)

수행명세서 **[1.2 AI에게 같은 영상 보여주기]** 의 산출물:
> "같은 영상을 AI saliency 모델에 입력 → AI가 주목한 영역에 대한 heatmap 얻기"

## 0. 결론 요약
- **모델**: SalM² (SaliencyMamba, AAAI 2025) — 명세서 목록의 드라이버 주의 saliency 모델. 초경량(0.06M 파라미터) + 내부 CLIP(top-down) 분기. BDDA(실주행 대시캠 시선) 사전학습 가중치 사용.
- **데이터**: DADA-2000 (본인 Drive 분할 ZIP을 rclone으로 확보) 중 **99개 클립**(32개 사고 카테고리에 고르게 분산), **31,713 RGB 프레임**.
- **산출**: 각 프레임의 AI saliency heatmap(overlay + grayscale) + 클립별 평균 heatmap.

## 1. 디렉터리 구조
```
Human_performance/
├─ SaliencyMamba/                 # SalM² 저장소 + 추론 코드
│   ├─ ckpts_dl/                   # 사전학습 가중치 (BDDA / DrFixD_rainy / TrafficGaze)
│   ├─ run_saliency.py             # 범용 추론(단일 이미지/폴더)
│   └─ utils/models/SalMM.py       # 모델 정의
├─ extract_dada.py                 # 분할 ZIP(cat본) 전용 추출기 (Zip64 디스크 오프셋 복원)
├─ run_dada_heatmaps.py            # DADA 99클립 배치 추론 → heatmap
├─ DADA2000_raw/                   # 원본 분할 ZIP(z01~z05,zip) + 재조립본 DADA2000_full.zip
├─ DADA2000_extracted/DADA2000/<cat>/<clip>/{images,maps}/   # 추출된 프레임 + 사람 GT
├─ AI_heatmaps/<cat>_<clip>/       # ★ 최종 산출물
│   ├─ overlay/<frame>.jpg         #   원본 위 jet heatmap (시각화)
│   ├─ saliency/<frame>.png        #   grayscale saliency (사람 map과 정량비교용)
│   ├─ MEAN_overlay.jpg            #   클립 전체 평균 AI 주의 분포
│   └─ MEAN_saliency.{png,npy}
├─ RCLONE_가이드.md                # 데이터 확보(할당량 우회) 가이드
└─ README_AI_heatmap.md            # (이 파일)
```

## 2. 환경
- venv: `salm2_env/` (시스템 torch 2.11+cu126 / mamba_ssm / causal_conv1d 상속, torchvision 0.26.0+cu126 + timm 격리 설치, numpy 1.26.4)
- GPU: RTX 2080 Ti (sm75), CUDA 12.6

## 3. 재실행 방법
```bash
cd /root/Workspace_Lecture/Human_performance
source salm2_env/bin/activate

# (A) 단일 이미지/폴더 빠른 확인
python SaliencyMamba/run_saliency.py \
    --weights SaliencyMamba/ckpts_dl/model_best_salmm_BDDA_256x256_incomplete.tar \
    --input <이미지 또는 폴더> --output out --aggregate

# (B) DADA 추출본 전체(99클립) 배치 추론
python run_dada_heatmaps.py --batch 16 --gpu 0
#   다른 가중치로:  --weights SaliencyMamba/ckpts_dl/model_best_salmm_TrafficGaze_256x256_incomplete.tar
#   프레임 샘플링:  --stride 5
```

## 4. 모델 입출력 메모
- 입력: RGB 프레임 1장(임의 해상도 → 내부 256×256 리사이즈, /255 정규화). top-down 어노테이션 **불필요**(CLIP ViT-B/32가 같은 이미지에서 내부 계산).
- 출력: 단일 채널 saliency map(sigmoid, 0~1) → 원본 크기로 업샘플 후 per-frame min-max 정규화.

## 5. 다음 단계(명세서 [1.3] 사람 vs AI 비교)와의 연결
- `saliency/*.png` (AI) ↔ `DADA2000_extracted/.../maps/*.png` (사람 eye-tracker GT)를 픽셀단위 비교.
- 지표: KLD / NSS / AUC-Judd / CC. (grayscale saliency를 그대로 입력으로 사용 가능)
- `MEAN_saliency.npy`는 클립 단위 공간 분포 분석(중앙 vs 주변 등 [1.4])에 사용.

## 6. 주의/한계
- 가중치 파일명에 `_incomplete` 표기(저자 제공). DADA가 아닌 BDDA/TrafficGaze/DrFixD로 학습된 가중치를 DADA에 **cross-inference** 한 결과임(도메인=실주행 대시캠으로 유사).
- 100개 목표 대비 클립 수 99개(카테고리 균등 샘플링 과정의 반올림). 필요 시 `/tmp/sel100.txt` 조정 후 재추출.
