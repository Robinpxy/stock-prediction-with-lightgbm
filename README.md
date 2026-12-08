# Stock Price and Direction Prediction Using LightGBM
# 基于 LightGBM 的股票价格与涨跌方向预测

## 1. Project Overview | 项目简介

An independent financial machine learning project exploring stock price and direction prediction using synthetic multi-factor data and LightGBM models. The project covers the complete machine learning workflow, including data generation, preprocessing, feature engineering, model training, performance evaluation, and model interpretation.

本项目为个人金融机器学习探索性研究，基于模拟多因子数据，利用 LightGBM 模型预测股票价格及涨跌方向。项目涵盖数据生成、数据预处理、特征工程、模型训练、绩效评价及模型可解释性分析等完整机器学习流程。

## 2. Dataset | 数据集

| Item / 项目 | Description / 说明 |
|---|---|
| Data Source / 数据来源 | Synthetic data generated with NumPy / NumPy 模拟数据 |
| Sample Period / 样本区间 | 2020–2023 |
| Stock Universe / 股票池 | 20 stocks / 20只股票 |
| Industries / 行业 | 5 industries / 5个行业 |
| Raw Observations / 原始样本量 | 20,860 |
| Prediction Horizon / 预测期限 | 20 trading observations / 20个交易观测日 |
| Train/Validation/Test Split / 数据集划分 | 70% / 15% / 15% |
| Random Seed / 随机种子 | 42 |

## 3. Methodology | 研究方法

### 3.1 Data Preprocessing | 数据预处理

- Missing value detection and treatment / 缺失值检测与处理
- Logarithmic transformation / 对数变换
- Industry label encoding / 行业标签编码
- Feature distribution and correlation analysis / 特征分布及相关性分析
- Chronological dataset splitting / 按时间顺序划分数据集

### 3.2 Feature Engineering | 特征工程

| Category / 类别 | Features / 特征 |
|---|---|
| Price / 价格 | OHLC prices |
| Liquidity / 流动性 | Volume, turnover, Amihud illiquidity |
| Valuation / 估值 | PE, PB, dividend yield |
| Size / 规模 | Market capitalization |
| Technical / 技术指标 | MA20, RSI14, daily price range |
| Risk / 风险 | Rolling volatility, Beta |
| Market / 市场 | Market index, market volume, advance-decline ratio |
| Industry / 行业 | Industry index, turnover, relative strength |

### 3.3 LightGBM Regression | 回归模型

Predict the closing price of each stock 20 trading observations ahead.

预测每只股票未来20个交易观测日后的收盘价。

**Regression Target:** `y(i,t) = P(i,t+20)`

- LightGBM regression with early stopping / 带早停机制的回归模型
- PCA dimensionality reduction / 主成分分析降维
- Hyperparameter grid search / 超参数网格搜索
- MAE-based model evaluation / 基于平均绝对误差的模型评价
- SHAP-based feature interpretation / 基于 SHAP 的特征解释

### 3.4 LightGBM Classification | 分类模型

Predict whether the stock price will increase over the next 20 trading observations.

预测股票在未来20个交易观测日后的价格是否上涨。

**Classification Target:** `y(i,t) = 1 if P(i,t+20) > P(i,t), otherwise 0`

- LightGBM binary classification / 二分类模型
- Kolmogorov–Smirnov (KS) feature analysis / KS 特征区分度检验
- ROC and Precision-Recall curve analysis / ROC及PR曲线分析
- Classification threshold analysis / 分类阈值分析
- Feature importance and SHAP analysis / 特征重要性及模型解释

## 4. Experimental Results | 实验结果

### Regression | 回归模型

| Model / 模型 | Test MAE |
|---|---:|
| LightGBM | 111.9181 |
| LightGBM + PCA | 111.9505 |

PCA dimensionality reduction did not improve prediction accuracy in this experiment.

在本次实验中，PCA 降维未能改善模型的预测精度。

### Classification | 分类模型

| Metric / 评价指标 | Test Result / 测试集结果 |
|---|---:|
| ROC-AUC | 0.8231 |
| Average Precision | 0.8089 |
| Accuracy / 准确率 | 74.40% |
| Precision / 精确率 | 73.79% |
| Recall / 召回率 | 73.43% |
| F1 Score | 0.7361 |

### Classification Threshold Analysis | 分类阈值分析

| Threshold / 阈值 | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| 0.4 | 0.72 | 0.66 | 0.90 | 0.76 |
| 0.5 | 0.74 | 0.74 | 0.73 | 0.74 |
| 0.6 | 0.70 | 0.84 | 0.47 | 0.60 |

The results illustrate the trade-off between precision and recall under different classification thresholds.

实验结果展示了不同分类阈值下精确率与召回率之间的权衡。

