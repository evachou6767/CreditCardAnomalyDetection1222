# CreditCardAnomalyDetection1222

信用卡盜刷異常偵測（Credit Card Fraud Anomaly Detection）專案：彙整 `creditcard.csv` 探索性資料分析（EDA）報告與 **9 種互補異常偵測／分類演算法**的精簡說明及實作程式碼。

> **資料集提醒**：`creditcard.csv`（143.84 MB）因檔案較大未上傳至本 Repository，請自行放置於工作目錄後執行各模型程式。

---

## 一、探索性資料分析（EDA）

- 完整報告：[**20261222.md**](./20261222.md)

### 關鍵摘要

- **資料規模**：284,807 筆 × 31 欄（無缺漏值、無無限值、無負數金額），橫跨 48 小時（2 天）。
- **重複資料**：完全重複的額外紀錄共 **1,081 筆**（正常 1,062 筆、盜刷 19 筆）；建模切分前應先去重。
- **極端類別不平衡**：正常 **284,315 筆（99.8273%）** vs 盜刷 **492 筆（0.1727%）**，比例約 **`1 : 577.88`**。
- **金額與時間特徵**：盜刷金額呈現兩極化（`Amount = 0` 盜刷率達 **1.48%**，`(0, 10]` 佔盜刷總數 **45.12%**）；深夜離峰時段盜刷率飆升（**`02:00` 達 1.7127%**、**`04:00` 達 1.0412%**）。
- **關鍵區辨特徵**：`V14`（KS=`0.8428`）、`V10`（KS=`0.8043`）、`V12`（KS=`0.7839`）、`V4`（KS=`0.7664`）、`V11`（KS=`0.7561`）、`V17`（`|r|=0.3265`）；且 `V1`–`V28` 彼此高度正交（非對角線最大 `|r| = 2.32e-14`）。
- **離群值訊號**：`V14` 的 IQR 離群區間涵蓋 **87.40%** 的盜刷，`V11` 的 IQR 離群值中有 **37.69%** 為盜刷，**切勿盲目刪除離群值**。

---

## 二、九種異常偵測演算法總覽

| # | 演算法 | 類型 / 機制 | 適合情境與特色 | 說明與程式碼 | 額外套件 |
| :-: | --- | --- | --- | --- | --- |
| 1 | **Isolation Forest**（孤立森林） | 無監督／樹型隔離 | 不需標籤、訓練快，直接利用「少數且偏離」特性隔離極端盜刷 | [model_isolation_forest.md](./model_isolation_forest.md) | `scikit-learn` |
| 2 | **Autoencoder**（自編碼器） | 半監督／深度學習重建誤差 | 僅用正常交易訓練，可捕捉非線性互動並偵測未知型態盜刷 | [model_autoencoder.md](./model_autoencoder.md) | `scikit-learn`, `torch` |
| 3 | **XGBoost**（極端梯度提升樹） | 監督式／成本敏感 Boosting | 以 `scale_pos_weight` 處理不平衡，有標籤場景下 **PR-AUC** 主力 | [model_xgboost.md](./model_xgboost.md) | `scikit-learn`, `xgboost` |
| 4 | **Local Outlier Factor**（LOF） | 半監督／密度型 | 擅長偵測「局部區域密度偏低」的異常（抽樣正常樣本加速） | [model_lof.md](./model_lof.md) | `scikit-learn` |
| 5 | **One-Class SVM** | 半監督／核方法邊界型 | 學習正常交易非線性緊緻邊界（`Nystroem + SGDOneClassSVM` 加速） | [model_one_class_svm.md](./model_one_class_svm.md) | `scikit-learn` |
| 6 | **Logistic Regression** | 監督式／成本敏感線性基準 | `V1`–`V28` 無共線性下訓練極快、係數清晰可解釋，最適合當基準線 | [model_logistic_regression.md](./model_logistic_regression.md) | `scikit-learn` |
| 7 | **Gaussian Mixture Model**（GMM） | 半監督／機率密度估計 | 僅用正常交易擬合多群集高斯分佈，輸出對數機率密度分數 | [model_gmm.md](./model_gmm.md) | `scikit-learn` |
| 8 | **LightGBM**（輕量梯度提升樹） | 監督式／Leaf-wise Boosting | 訓練極快、記憶體低，可與 XGBoost 並列為主力模型或做 Blending | [model_lightgbm.md](./model_lightgbm.md) | `scikit-learn`, `lightgbm` |
| 9 | **Random Forest**（隨機森林） | 監督式／Bagging 集成樹 | 抗雜訊與穩定度高，提供 Boosting 之外的穩健對照模型 | [model_random_forest.md](./model_random_forest.md) | `scikit-learn` |

---

## 三、共同前處理與評估準則

九份程式碼均採用一致且無資料洩漏（No Data Leakage）的流程：

1. **去重防洩漏**：先執行 `drop_duplicates()` 移除 1,081 筆完全重複列，再切分訓練／驗證／測試集。
2. **保留離群值**：不剔除 IQR 離群值，避免丟失關鍵盜刷訊號。
3. **EDA 衍生特徵**：
   - `log_amount = np.log1p(Amount)`（修正高度右偏 `skew = 16.98`）
   - `is_zero_amount = (Amount == 0).astype(int)`
   - `hour_sin`、`hour_cos`（由 `(Time / 3600) % 24` 進行週期編碼）
4. **特徵縮放與門檻調整**：`RobustScaler` 僅在訓練集 `fit`；決策門檻僅使用驗證集挑選。
5. **評估指標**：避免使用 Accuracy（全猜正常即達 99.83%），統一採用 **PR-AUC（Average Precision）、ROC-AUC、Confusion Matrix、Precision / Recall / F1**。

---

## 四、環境安裝

```bash
# 基礎套件與 scikit-learn（涵蓋 IF、LOF、One-Class SVM、Logistic Regression、GMM、Random Forest）
pip install pandas numpy scikit-learn

# XGBoost / LightGBM（演算法三、八）
pip install xgboost lightgbm

# PyTorch（演算法二：Autoencoder）
pip install torch
```

---

## 五、專案目錄結構

```text
CreditCardAnomalyDetection1222/
├── README.md                      # 專案總覽與索引（本檔）
├── 20261222.md                    # creditcard.csv EDA 完整報告
├── model_isolation_forest.md      # 演算法一：Isolation Forest
├── model_autoencoder.md           # 演算法二：Autoencoder
├── model_xgboost.md               # 演算法三：XGBoost
├── model_lof.md                   # 演算法四：Local Outlier Factor
├── model_one_class_svm.md         # 演算法五：One-Class SVM
├── model_logistic_regression.md   # 演算法六：Logistic Regression
├── model_gmm.md                   # 演算法七：Gaussian Mixture Model
├── model_lightgbm.md              # 演算法八：LightGBM
├── model_random_forest.md         # 演算法九：Random Forest
└── 20261223/                      # 2026-12-23 執行紀錄與環境相關檔案
```
