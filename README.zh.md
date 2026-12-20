[한국어](README.md) | [English](README.en.md) | [简体中文](README.zh.md)

# 预测与判断校准（Calibration）训练器 · Calibration Trainer OSS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

一个无需单独服务器或构建工具、可直接在浏览器中运行的**本地优先（Local-First）判断校准训练器**，以及一个对导出的预测日志（JSON/CSV）进行定量验证与重新校准的**零依赖 Python 3 分析 CLI（`calibration_metrics.py`）**。

A zero-build, local-first web trainer for epistemic calibration paired with a zero-dependency Python 3 analysis CLI (`calibration_metrics.py`) implementing Murphy (1973) Brier score decomposition, ECE/MCE, log loss, and post-hoc temperature scaling.

---

## 主要功能

- **Web 训练器（`index.html`）**
  - 30 秒记录一次预测（命题、置信度 `0%–100%`、分类、预定判定日期、一行依据）
  - 自动计算 Brier 分数、过度自信偏差（`平均置信度 - 实际实现率`）、5-bin SVG 校准曲线（`y = x`）
  - 一行事后复盘（Post-Mortem）、`localStorage` 自动保存以及 JSON 导出/导入
- **定量校准分析 CLI（`calibration_metrics.py`）**
  - **Brier Score 与 Murphy (1973) 三分解**：$\text{Brier} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$
  - **ECE / MCE**：各区间的期望与最大校准误差
  - **Log Loss（交叉熵）**以及基于黄金分割搜索的**温度缩放（Temperature Scaling）**重新校准
  - 支持 JSON / CSV 输入，并提供离线 `--demo` 模式

## 文件结构

```text
.
├── index.html                           # 单文件 Web 应用（HTML/CSS/JS）
├── calibration_metrics.py               # Python 3 零依赖校准指标与重新校准 CLI
├── tests/
│   └── test_calibration_metrics.py      # pytest 单元测试
├── README.md
├── LICENSE                              # MIT License
└── .gitignore
```

## 快速开始

### 1. 运行 Web 应用
```bash
python3 -m http.server 8000
# http://localhost:8000
```

### 2. Python 校准分析 CLI
```bash
# 使用合成数据运行校准指标 + 温度缩放
python3 calibration_metrics.py --demo --recalibrate

# 分析从 Web 应用导出的 JSON 日志（JSON 输出）
python3 calibration_metrics.py --input predictions.json --bins 5 --recalibrate --json
```

### 3. 运行测试
```bash
pytest -q
```

## 许可证

[MIT License](LICENSE) © 2026 ohhyeongeun
