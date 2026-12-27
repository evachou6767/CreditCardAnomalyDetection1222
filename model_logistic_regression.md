# 演算法六：Logistic Regression（成本敏感邏輯迴歸）

> **類型**：監督式（Supervised）／線性機率基準模型（Interpretable Linear Baseline）  
> **適用資料**：`creditcard.csv`（284,807 筆、盜刷率 0.1727%、類別比 `1 : 577.88`）

## 一、核心原理

- 將所有特徵進行線性加權總和後，透過 **Sigmoid 函數**映射為 `0`–`1` 之間的盜刷機率：
  $$P(y=1 \mid x) = \frac{1}{1 + e^{-(w^\top x + b)}}$$
- 透過 **`class_weight="balanced"`** 提高少數類別（盜刷）的損失權重，避免模型偏向預測全部為正常交易。
- 透過 L2 正則化（參數 `C`）防止係數發散，並可直接解讀每個特徵的正負方向與影響幅度。

## 二、為何適合本資料集

- EDA 已驗證 **`V1`–`V28` 彼此完全正交（最大非對角 `|r| = 2.32e-14`）**，代表**幾乎沒有多重共線性**，是線性模型最理想的輸入條件。
- 且多數關鍵特徵（`V17`、`V14`、`V12`、`V10`、`V16`、`V11`、`V4`）與盜刷具有明顯單調方向性，邏輯迴歸往往能用不到 1 秒的訓練時間取得相當強勁的基準表現。
- 在金融風控與稽核場景中具備**高度可解釋性**，也適合用來檢驗進階模型（如 XGBoost / Autoencoder）是否真的帶來實質增益。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 訓練極快、輸出機率校準穩定、無共線性下係數清晰可解釋、最適合當作基準線 |
| **缺點** | 僅能學習線性決策邊界，無法自動捕捉特徵間複雜的非線性互動 |
| **關鍵參數** | `class_weight="balanced"`（處理極端不平衡）、`C`（正則化強度的倒數，建議以驗證集在 `[0.01, 0.1, 1.0, 10.0]` 間挑選）、`max_iter`（`1000`） |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn
```

## 五、精簡實作程式碼

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


def load_and_engineer(path: str = "creditcard.csv") -> tuple[pd.DataFrame, pd.Series]:
    # 1. 讀取並去除完全重複列（避免資料洩漏）
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)

    # 2. 依據 EDA 建議衍生特徵
    hour = (df["Time"] / 3600.0) % 24.0
    df["log_amount"] = np.log1p(df["Amount"])
    df["is_zero_amount"] = (df["Amount"] == 0).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    return df.drop(columns=["Class", "Time", "Amount"]), df["Class"]


def main():
    X, y = load_and_engineer("creditcard.csv")

    # 切分 訓練 / 驗證 / 測試（驗證集用於門檻調整）
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    # 3. 僅在訓練集擬合 RobustScaler（降低極端值對梯度下降的干擾）
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 4. 訓練成本敏感 Logistic Regression
    model = LogisticRegression(
        class_weight="balanced",
        C=1.0,
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    # 5. 在驗證集上找出最佳 F1 門檻（避免偷看測試集）
    val_prob = model.predict_proba(X_val_s)[:, 1]
    prec, rec, thresh = precision_recall_curve(y_val, val_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 6. 在測試集上評估
    test_prob = model.predict_proba(X_test_s)[:, 1]
    y_pred = (test_prob >= best_thr).astype(int)

    print(f"Best Threshold (val F1): {best_thr:.4f}")
    print(f"PR-AUC                 : {average_precision_score(y_test, test_prob):.4f}")
    print(f"ROC-AUC                : {roc_auc_score(y_test, test_prob):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # 7. 查看影響力最大的前 10 個係數（依絕對值排序）
    coef = pd.Series(model.coef_[0], index=X.columns)
    top10 = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10)
    print("\nTop 10 Coefficients (Standardized/Robust Scaled):")
    print(top10.round(4).to_string())


if __name__ == "__main__":
    main()
```

> **實務建議**：使用 `class_weight="balanced"` 時，預測機率會被系統性往上推高，因此**務必透過驗證集 PR 曲線重調決策門檻**，切勿直接沿用預設的 `0.5`。
