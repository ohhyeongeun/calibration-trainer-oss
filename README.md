[한국어](README.md) | [English](README.en.md) | [简体中文](README.zh.md)

# 예측·판단 교정(Calibration) 훈련기 · Calibration Trainer OSS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

별도의 서버나 빌드 도구 없이 브라우저에서 바로 동작하는 **로컬 우선(Local-First) 판단 교정 훈련기**와, 내보낸 예측 로그(JSON/CSV)를 정량 검증·재보정하는 **무의존성 Python 3 분석 CLI(`calibration_metrics.py`)**입니다.

A zero-build, local-first web trainer for epistemic calibration paired with a zero-dependency Python 3 analysis CLI (`calibration_metrics.py`) implementing Murphy (1973) Brier score decomposition, ECE/MCE, log loss, and post-hoc temperature scaling.

---

## 주요 기능 / Features

- **웹 훈련기 (`index.html`)**
  - 30초 예측 기록 (명제, 확신도 `0%–100%`, 분류, 판정 예정일, 1줄 근거)
  - 자동 Brier 점수, 과신 편향(`평균 확신도 - 실제 실현율`), 5-bin SVG 보정 곡선(`y = x`)
  - 1줄 사후 회고(Post-Mortem), `localStorage` 자동 저장 및 JSON 내보내기/가져오기
- **정량 교정 분석 CLI (`calibration_metrics.py`)**
  - **Brier Score & Murphy (1973) 3분해**: $\text{Brier} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$
  - **ECE / MCE**: 구간별 기대·최대 보정 오차
  - **Log Loss (Cross-Entropy)** 및 황금분할 탐색 기반 **온도 스케일링(Temperature Scaling)** 재보정
  - JSON / CSV 입력 지원 및 오프라인 `--demo` 모드

## 파일 구조 / Repository Layout

```text
.
├── index.html                           # 단일 파일 웹 앱 (HTML/CSS/JS)
├── calibration_metrics.py               # Python 3 무의존성 보정 지표·재보정 CLI
├── tests/
│   └── test_calibration_metrics.py      # pytest 단위 테스트
├── README.md
├── LICENSE                              # MIT License
└── .gitignore
```

## 빠른 시작 / Quick Start

### 1. 웹 앱 실행
```bash
python3 -m http.server 8000
# http://localhost:8000
```

### 2. Python 교정 분석 CLI
```bash
# 합성 데이터로 보정 지표 + 온도 스케일링 실행
python3 calibration_metrics.py --demo --recalibrate

# 웹 앱에서 내보낸 JSON 로그 분석 (JSON 출력)
python3 calibration_metrics.py --input predictions.json --bins 5 --recalibrate --json
```

### 3. 테스트 실행
```bash
pytest -q
```

## 라이선스 / License

[MIT License](LICENSE) © 2026 ohhyeongeun
