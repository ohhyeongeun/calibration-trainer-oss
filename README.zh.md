[한국어](README.md) | [English](README.en.md) | [简体中文](README.zh.md)

# 预测与判断校准（Calibration）训练器 · Calibration Trainer OSS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

一个无需单独服务器或构建工具、可直接在浏览器中运行的**本地优先（Local-First）判断校准训练器**，以及一个对导出的预测日志（JSON/CSV）进行定量验证与重新校准的**零依赖 Python 3 分析 CLI（`calibration_metrics.py`）**。

A zero-build, local-first web trainer for epistemic calibration paired with a zero-dependency Python 3 analysis CLI (`calibration_metrics.py`) implementing Murphy (1973) Brier score decomposition, ECE/MCE, log loss, and post-hoc temperature scaling.

也可使用 [Rust CLI（构建与使用说明）](rust/README.md) 读取日志备份和 CSV 文件。

---

## 主要功能

- **韩语网页训练器：**记录判定标准和反证，在截止日前更新概率。判定后可查看最终及时间加权 Brier 分数，以及十区间校准表。数据保存在 IndexedDB。JSON 用于恢复和 CLI 分析，网页 CSV 用于电子表格。
- **Python CLI：**报告原始 Brier 分数、用区间平均概率计算的 Brier 分数、两者差值、Murphy 分解、ECE/MCE 及对数损失。Murphy 三项重构的是分箱后的分数。温度缩放的对比基于拟合样本，不代表样本外效果。
- 网页来自[认知资源项目 09](https://github.com/ohhyeongeun/cognitive-resource-project/tree/76afc653993ea768af4db1376dc9f4c258e5aa5d/09-calibration)，保留[原 MIT 版权声明](LICENSE.web)。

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
python3 calibration_metrics.py --input predictions.json --bins 5 --json
```

### 3. 运行测试
```bash
python3 -m pytest -q
```

## 许可证

[MIT License](LICENSE) © 2026 ohhyeongeun
