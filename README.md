# Human Performance — DADA-2000 AI Saliency (수행명세서 [1.2])

운전 영상(DADA-2000)에 **AI saliency 모델**을 적용해 "AI가 주목한 영역" heatmap을 만들고,
**사람 시선(eye-tracking) vs AI**를 비교하기 위한 코드/뷰어 저장소입니다.

## 🎬 뷰어 (팀원 공유용) — `viewer_human/`
950개 **ego-car 클립**마다 **[원본 | 사람 시선(human gaze) | SalM²(AI)]** 3단 애니메이션으로
어디를 보는지 육안 비교. 카테고리 필터 · 검색 · **재생속도 슬라이더** 제공.

### 보는 방법
**A. GitHub Pages (추천 — 클릭만):** 저장소 Settings → Pages → 브랜치 배포 →
생성된 URL 끝에 `/viewer_human/` 붙여 접속.

**B. 로컬 실행:**
```bash
cd viewer_human
python -m http.server 8000
# 브라우저에서 http://localhost:8000
```
> ⚠️ `index.html`을 더블클릭(file://)하면 `clips.json` 로드가 브라우저 보안에 막힙니다.
> 반드시 Pages 또는 http.server로 HTTP 접속하세요.

## 📊 대상 데이터 — 13개 ego-car 카테고리 / 950 클립
DADA-2000 사고 카테고리 중 **ego-car 관련(1~18) & 클립 ≥10개**만 선별:
`{1,3,4,5,6,7,8,9,10,11,12,14,18}` (= 950 클립). 카테고리 의미는 뷰어 카드/`clips.json`의 situation 참고.

## 🧠 AI saliency 모델
| 모델 | 종류 | 상태 |
|------|------|------|
| **SalM²** (SaliencyMamba, AAAI'25) | 운전특화·비디오 | ✅ 완료 |
| **UNISAL** (ECCV'19) | 일반 비디오 saliency | 진행/예정 |
| **TASED-Net** (ICCV'19) | 일반 비디오(3D-CNN) | 진행/예정 |

## 📁 코드
- `extract_dada_all.py` — DADA-2000 분할 ZIP을 재조립 없이 직접 추출 (Zip64 디스크오프셋 복원)
- `filter_egocar950.py` — 13카테고리·950 ego-car 클립 선별
- `run_dada_heatmaps.py` / `run_unisal_950.py` / `run_tased_950.py` — 각 모델 saliency 생성
- `compute_salm2_stats.py` — 클립별 공간통계 CSV (center_mass, centroid, peak, dist_to_center, entropy …)
- `build_human_viewer.py` — 뷰어 스프라이트 + clips.json 생성
- `salm2_spatial_stats_950.csv` — SalM² 950클립 공간통계 (model/dataset/clip_uid 포함)

## 🔁 재현 (모델 직접 실행 시)
서드파티 모델은 각자 clone/가중치 다운로드 필요 (용량 때문에 미포함):
- SalM²: https://github.com/zhao-chunyu/SaliencyMamba (가중치: releases `supp`)
- UNISAL: https://github.com/rdroste/unisal
- TASED-Net: https://github.com/MichiganCOG/TASED-Net (가중치 Google Drive)

데이터셋 DADA-2000은 용량(>100GB) 때문에 미포함. 확보법은 `RCLONE_가이드.md` 참고.
스크립트 내 경로는 절대경로이므로 환경에 맞게 수정 필요.

## ❌ 저장소에 미포함 (`.gitignore`)
원본 데이터(`DADA2000_raw`, `DADA2000_extracted`), 모델별 원본 결과(`AI_heatmaps*`),
가상환경(`salm2_env`), 모델 클론 — 뷰어 동작엔 불필요.
