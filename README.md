<div align="center">

# 🛰️ Trone

### 신뢰도 기반 GPS-Free 드론 위치추정 및 항법

**GPS가 끊겨도, 카메라와 위성 지도만으로 위치를 바로잡습니다.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![추가 학습 없음](https://img.shields.io/badge/추가_학습-없음-2ea44f?style=flat-square)

2026 종합설계 · Trone 팀

[핵심 아이디어](#-핵심-아이디어) · [동작 방식](#-동작-방식) · [결과](#-주요-결과) · [시작하기](#-시작하기) · [팀](#-팀)

<img src="docs/images/nav_demo.gif" width="820" alt="같은 구간을 VIO-only, Bearing-UAV, Trone으로 비행한 비교 영상">

<sub>실제 비행 949 m 한 구간의 예시. 최종 오차 <b>Trone 17 m</b> · VIO-only 83 m · Bearing-UAV 104 m (전체 결과는 아래 표)</sub>

</div>

<br>

| 🎯 1 km 항법 성공률 | 🌏 설정 확정 후 처음 시험한 데이터 | ⚡ 걸음당 처리 시간 |
| :---: | :---: | :---: |
| **44.6% → 77.2%** | **84.7% · 86.4%** | **3.57초 → 1.48초** |
| Bearing-UAV → Trone (92구간) | AerialVL 85구간 · VPAIR 118구간 | T4 GPU, 경량화 전 → 후 |

## 💡 핵심 아이디어

드론 사진을 위성 지도와 맞춰 보면 위치를 알 수 있다. 그런데 **틀린 매칭을 한 번 믿으면 다음 지도도 잘못 골라서 오차가 연쇄적으로 쌓인다.**

그래서 매칭을 더 정확하게 만드는 대신, **매칭을 언제 믿고 언제 버릴지**를 설계했다.

| | 구성 | 하는 일 |
| :---: | --- | --- |
| 🔍 | **LoMa 4방향 매칭** | 공개 매처로 사진을 90°씩 돌려 가며 지도와 맞춘다. inlier가 15개 이상이면 바로 멈춘다 |
| 🚧 | **R1 · Inlier Gate** | inlier가 15개 미만이면 "모름"으로 보고 매칭을 버린다 |
| 🧭 | **R4 · Neighbor Recovery** | "모름"이면 이웃 블록에서 위치를 다시 찾는다. 없으면 VIO 추측 위치로 간다 |

> **최종 v1 = LoMa 4방향 + R1 + R4(경량)**

## 🔧 동작 방식

```mermaid
flowchart LR
    A["📷 드론 사진<br/>64 × 64 m"] --> C
    B["🗺️ 지도 블록<br/>128 × 128 m"] --> C
    C["LoMa 매칭<br/>4방향 회전"] --> D["MAGSAC++<br/>틀린 짝 제거"]
    D --> E{"R1<br/>inlier ≥ 15?"}
    E -- "예" --> F["✅ 매칭 위치"]
    E -- "모름" --> G{"R4<br/>이웃에서 찾음?"}
    G -- "예" --> F
    G -- "아니오" --> H["🧭 VIO 추측 위치"]
    F --> I["다음 지도 블록 선택"]
    H --> I
    I -. "다음 사진" .-> B
```

<details>
<summary><b>R4가 위치를 되찾는 모습</b></summary>
<br>
<div align="center">
<img src="docs/images/r4_demo.gif" width="820" alt="R1만 쓸 때와 R1 + R4를 쓸 때를 비교한 영상">
<br>
<sub>R4가 결과를 바꾼 구간의 예시. R1만 쓰면 98 m, R4를 더하면 7 m. 평가용 92구간 중 R4로 도착 결과가 바뀐 구간은 2개다.</sub>
</div>
</details>

<details>
<summary><b>R4 세부 규칙</b></summary>

- 지금 블록은 이미 구한 매칭 결과를 다시 쓰고, 상하좌우 이웃 4칸은 마지막으로 믿은 방향 하나로만 매칭한다(inlier ≥ 15).
- 5·10·15번째 연속 실패에서는 대각선까지 3×3을 본다(inlier ≥ 20).
- 통과한 답 중 추측 위치에 가장 가까운 것을 쓴다.

</details>

<details>
<summary><b>단계별 코드</b></summary>

| 단계 | 코드 | 하는 일 |
| --- | --- | --- |
| 회전 탐색 | `imatch/pipeline.py` | 드론 사진을 돌려 각각 매칭, 조기 종료 |
| 매칭 | `imatch/matchers.py` | LoMa(`loma`, 지도 특징 캐시 `loma-cache`), RoMa v2, SIFT-LightGlue, OpenCV SIFT |
| 검증 | `imatch/geometry.py` `magsac` | MAGSAC++로 틀린 짝 제거 |
| 위치·heading | `imatch/geometry.py` `pose_from_homography` | 사진 중심을 지도로 옮겨 위치, 회전 성분으로 heading |
| 항법 | `imatch/nav.py`, `imatch/replay.py` | R0·R1·R4, 블록 선택, 추측 항법, 이동 오차 모의(`vio`, `vio2`, `vio4`) |
| 지도 블록 | `imatch/blocks.py` | 지도 격자, 이웃 블록, 큰 지도 타일 읽기 |
| 평가 | `imatch/metrics.py` | 실패 정의, McNemar 검정 |

</details>

## 📊 주요 결과

도착 성공은 **구간 끝 오차 40 m 이내**이고, 더 엄격한 20 m도 함께 본다. 비교는 같은 구간끼리 짝지은 McNemar 검정이다.

### 1 km 연속 항법 (UAV-VisLoc 92구간)

| 방법 | 40 m 이내 | 20 m 이내 | 오차 중앙값 | 걸음당 시간 |
| --- | :---: | :---: | :---: | :---: |
| VIO-only (매칭 없음) | 60.9% (56) | 27.2% (25) | 33.1 m | 0초 |
| Bearing-UAV | 44.6% (41) | 20.7% (19) | 62.5 m | 0.05–0.09초 |
| 다른 기존 모델 5종 | 10.9–30.4% (10–28) | 4.3–14.1% (4–13) | 60.5–137.7 m | 0.14–1.54초 |
| LoMa만 (항상 믿음) | 44.6% (41) | 27.2% (25) | 63.1 m | 0.79초 |
| LoMa + R1 | 75.0% (69) | 47.8% (44) | 20.8 m | 0.54초 |
| **Trone v1 (LoMa + R1 + R4)** | **77.2% (71)** | **48.9% (45)** | **20.3 m** | **1.48초** |

- **R1의 효과가 핵심이다.** 같은 LoMa에 "모름" 규칙 하나를 더해 41 → 69구간 (28 vs 0, p = 7e-09)
- Trone vs Bearing-UAV: 36 vs 6, p = 3e-06
- Trone vs VIO-only: 23 vs 8, p = 0.01

### 처음 시험한 지역

방법과 설정을 모두 정한 뒤 처음 돌린 결과다. 추가 학습은 없다.

| 데이터 | 지역 | 구간 | VIO-only | LoMa + R1 | **Trone v1** |
| --- | --- | :---: | :---: | :---: | :---: |
| AerialVL | 중국 칭다오 농촌 | 85 | 32.9% | 83.5% | **84.7%** |
| VPAIR | 독일, 고도 약 300 m | 118 | 16.9% | 85.6% | **86.4%** |

### 장거리

자르지 않은 비행 11개(2–83 km, 합계 481 km)를 출발 때만 GPS를 주고 날았다. **40 m 이내 비율**이고, 비행 수가 적어 참고 결과다.

| 지점 | 비행 수 | VIO-only | **Trone v1** |
| --- | :---: | :---: | :---: |
| 5 km | 10 | 20.0% | **60.0%** |
| 10 km | 9 | 11.1% | **66.7%** |
| 20 km | 8 | 25.0% | **87.5%** |
| 50 km | 7 | 0% | **71.4%** |

길을 잃어도 매칭되는 곳을 지나면 위치가 다시 맞춰진다. 자세히: [`visloc_nav_full`](experiments/2026-11-20_visloc_nav_full)

<details>
<summary><b>R4는 언제 도움이 되나</b></summary>

| 조건 | R1 → v1 (40 m 도착) | 짝 비교 |
| --- | --- | --- |
| 보통 이동 오차 (VisLoc·AerialVL·VPAIR·XIAN·도쿄 3D) | 차이 −1 ~ +2구간 | 모두 유의하지 않음 |
| 이동 오차 4배, VisLoc 개발용 77구간 × 새 seed 4개 | 137 → 155 / 308 | 22 vs 4, p = 0.0005 |
| 이동 오차 4배, XIAN-VisLoc 217구간 × seed 4개 | 575 → 633 / 868 | 64 vs 6, p = 2e-13 |
| 수십 km 장거리, 이동 오차 1·2·4배 | 이득 확인 안 됨 | p ≥ 0.074 |

R4는 **이동 센서 오차가 클 때**를 위한 보조 복구 장치다. 대신 걸음당 시간이 0.54초에서 1.48초로 늘어난다.

</details>

### ⚠️ 한계

- 기록된 비행 사진을 순서대로 넣은 **재생 실험**이다. 실제 기체에서는 날려 보지 않았다.
- VIO는 GPS 이동량에 오차를 넣은 **모의값**이다. GPS는 출발 위치, 사진 축척, 채점에도 썼다.
- 300 m 이하 짧은 비행에서는 VIO-only가 더 낫다.
- 처리 시간은 T4 GPU 기준이고, Jetson 같은 탑재 장비에서는 재지 않았다.

## 🚀 시작하기

```bash
pip install -r requirements.txt

# 1) 설치 확인 (CPU, 몇 초). 샘플 데이터를 data/im_t1_3d_1000/에 먼저 만든다 (data/README.md)
python scripts/run.py --data data/im_t1_3d_1000 --out outputs/check --matchers cv-sift --n 5 --device cpu

# 2) 최종 v1 항법 (GPU): 추측 항법, R1, 최종 v1을 같은 구간에서
python scripts/run_visloc_nav.py --data data/visloc/seq_eval --out outputs/v1 \
    --matcher loma-cache --angles 4 --stop-inl 15 --variants dr,r1,r4g0n5w20ac4

# 이동 오차 4배, 다른 seed
python scripts/run_visloc_nav.py ... --odo vio4 --seed 2027

# 3) Kaggle T4에서 돌리기
python scripts/kaggle/build_kernel.py --user <아이디> --dataset <아이디>/<데이터> --slug <이름> --args "..."
kaggle kernels push -p kaggle_kernels/<이름> --accelerator NvidiaTeslaT4
```

GTX 1650에서는 LoMa가 fp16에서 짝 0개를 돌려준다. `LOMA_FP32=1`을 붙이면 돌아간다. 보고용 숫자는 모두 Kaggle T4 기본 설정이다.

## 📁 폴더 구조

```
trone-imatch/
├── imatch/          파이프라인·항법 코드
├── scripts/         실행 스크립트
│   ├── run.py                단일 영상 매칭
│   ├── evaluate.py           짝지어 비교
│   ├── run_visloc_nav.py     실제 비행 재생 항법 (VisLoc, AerialVL, VPAIR 형식)
│   ├── run_nav.py            Bearing-UAV 3D 1 km 항법
│   ├── export_*.py           데이터셋 → 항법 구간 변환
│   └── kaggle/               Kaggle·Colab GPU 커널 만들기
├── experiments/     실험별 README(미리 정한 기준, 명령어, 결과)와 CSV
├── docs/            계획, 피드백, 실험 기록
└── data/            데이터 (git에 안 올림, data/README.md)
```

## 🗂️ 데이터

| 데이터 | 용도 | 분할 |
| --- | --- | --- |
| [Bearing-UAV-90K](https://arxiv.org/abs/2603.22153) (3D 렌더) | 매처·회전·"모름" 기준 고르기, 1 km 항법 | 학습 도시 = 개발용, SF·Singapore = 평가용 |
| UAV-VisLoc | 주 평가 (단일 1,738장, 항법 92구간) | 비행 줄마다 앞 20% 개발용, 나머지 평가용 |
| [AerialVL](https://github.com/hmf21/AerialVL), [VPAIR](https://arxiv.org/abs/2205.11567) | 처음 시험하는 지역 | 전부 평가용 |
| XIAN-VisLoc | R4 확인 실험 (비행 12개, 217구간) | 사전 등록 후 실행 |

결과를 보고 정한 규칙은 그 데이터로 판정하지 않는다. 예외는 두 가지(매처를 평가용 도시 k < 100으로 고름, R4 채택을 평가용 결과를 본 뒤 정함)이고, 각 실험 README에 적었다.

### 데이터 라이선스

데이터는 이 저장소에서 나눠주지 않는다. 각 배포처에서 직접 받아야 한다(2026-12-11 확인).

| 데이터·모델 | 라이선스 |
| --- | --- |
| [UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc) | 명시 없음, 인용 요청. 위성 지도는 Google Maps 이미지 |
| [Bearing-UAV-90K](https://huggingface.co/datasets/HaoyZhou/bearinguav) | 데이터는 명시 없음 ([코드](https://github.com/liukejia121/bearinguav)는 Apache-2.0) |
| [XIAN-VisLoc](https://huggingface.co/datasets/VERYBC/XIAN_Visloc) | 데이터는 명시 없음 ([코드](https://github.com/VERYBC/UCVL)는 Apache-2.0) |
| [AerialVL](https://huggingface.co/datasets/hmf21/AerialVL) | CC BY 4.0 |
| [VPAIR](https://github.com/AerVisLoc/vpair) | 학술용만, 상업 이용 금지 |
| [LoMa](https://github.com/davnords/loma) (매처) | 코드 MIT, LightGlue에서 온 매처 부분은 Apache-2.0 |

## 👥 팀

| 팀원 | 주요 역할 |
| --- | --- |
| **김이준** | 매처 선택(LoMa), 신뢰도 기준, R0·R1 항법, 지도 특징 캐시, R4 경량화·검증, AerialVL·VPAIR 구축 |
| **주희윤** | 블록 선택, R3·R4 설계, UAV-VisLoc 데이터 가공, 기존 모델 항법 비교, 장거리 실험 |
| **김재홍** | 배율·MAGSAC 실험, 단일 영상 모델 비교, Bearing-UAV 시퀀스 항법, ALTO 비교 |
| **강지민** | LoMa 경량 모델, 원 모델 속도 측정, 외부 데이터 변환, 8방향·4방향 비교, CorrMatchNet 항법 |

## 📚 참고

- [Bearing-UAV (CVPR 2026)](https://arxiv.org/abs/2603.22153): 출발점이 된 논문이자 비교 기준선
- [LoMa](https://github.com/davnords/loma): 기반 매처
- 이전 방향인 Grid Pooling(CSMG 교체)은 태그 [`grid-pooling-final`](https://github.com/yijuuuun/trone-imatch/tree/grid-pooling-final/grid_pooling)에 있다. 방향을 바꾼 계기는 [교수님 피드백](docs/00_교수님_피드백.md)에 있다.
