[한국어](README.md) | [English](README.en.md) | [简体中文](README.zh.md)

# 예측·판단 교정(Calibration) 훈련기 · Calibration Trainer OSS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

별도의 서버나 빌드 도구 없이 브라우저에서 바로 동작하는 **로컬 우선(Local-First) 판단 교정 훈련기**와, 내보낸 예측 로그(JSON/CSV)를 정량 검증·재보정하는 **무의존성 Python 3 분석 CLI(`calibration_metrics.py`)**입니다.

A zero-build, local-first web trainer for epistemic calibration paired with a zero-dependency Python 3 analysis CLI (`calibration_metrics.py`) implementing Murphy (1973) Brier score decomposition, ECE/MCE, log loss, and post-hoc temperature scaling.

웹 백업이나 CSV를 처리하는 [Rust CLI 빌드·실행 방법](rust/README.md)도 제공합니다.

---

## 주요 기능 / Features

- **한국어 웹 훈련기:** 해결 기준과 반증 사유를 적고, 마감 전 확률을 갱신합니다. 결과를 기록하면 최종·시간가중 브라이어 점수와 10구간 교정표를 볼 수 있습니다. 예측은 브라우저의 IndexedDB에 저장됩니다. JSON은 백업·복원과 CLI 분석용, 웹 CSV는 스프레드시트용입니다.
- **Python CLI:** 원래 예측의 브라이어 점수, 구간 평균으로 치환한 점수와 그 차이, Murphy 분해, ECE/MCE 및 로그 손실을 계산합니다. Murphy 3항의 합은 구간 평균으로 치환한 점수에 해당합니다. 온도 스케일링의 전후 비교는 같은 데이터에서 이루어지므로 표본외 성능이 아닙니다.
- 웹 화면은 [인지자원 확충 프로젝트 09](https://github.com/ohhyeongeun/cognitive-resource-project/tree/76afc653993ea768af4db1376dc9f4c258e5aa5d/09-calibration)에서 가져왔으며 [원본 저작권 고지](LICENSE.web)를 유지합니다.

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
python3 calibration_metrics.py --input predictions.json --bins 5 --json
```

### 3. 테스트 실행
```bash
python3 -m pytest -q
```

## 라이선스 / License

[MIT License](LICENSE) © 2026 ohhyeongeun
