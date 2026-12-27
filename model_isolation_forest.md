# 演算法一：Isolation Forest（孤立森林）

> **類型**：無監督式（Unsupervised）／樹型隔離式異常偵測  
> **適用資料**：`creditcard.csv`（284,807 筆、盜刷率 0.1727%）

## 一、核心原理

- 透過隨機挑選特徵與切分門檻建立多棵「孤立樹（Isolation Tree）」。
- **正常點**分佈密集，需要較多次切分才能被孤立（平均路徑較長）。
- **異常點**數量稀少且數值偏離主群體，往往只需少數幾次切分就被單獨隔開（平均路徑較短），因此異常分數較高。

## 二、為何適合本資料集

- EDA 顯示 `V14`、`V12`、`V10`、`V17`、`V11` 的極端離群區間即涵蓋 **60%–87%** 的盜刷交易，非常符合 Isolation Forest「少數且偏離」的假設。
- 即使未來面對**沒有標籤（或標籤延遲回填）**的新交易，也能直接進行異常偵測與評分。
- **不需移除離群值**，且計算複雜度低（近似線性），可輕鬆處理 28 萬筆資料。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 不需標籤、訓練速度快、對極端值與高維 PCA 特徵友善 |
| **缺點** | 無法直接利用已知盜刷標籤優化決策邊界；PR-AUC 通常低於監督式模型 |
| **關鍵參數** | `n_estimators`（樹的數量，建議 200–300）、`contamination`（預期異常比例，參考 EDA 可設 `0.0017` 或依驗證集門檻調整）、`max_samples`（每棵樹抽樣數，預設 `256`） |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn
```

## 五、精簡實作程式碼

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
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

    y = df["Class"]
    X = df.drop(columns=["Class", "Time", "Amount"])
    return X, y


def main():
    X, y = load_and_engineer("creditcard.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 3. 僅在訓練集擬合 RobustScaler（保留離群值訊號）
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 4. 建立並訓練 Isolation Forest（無監督：不使用 y_train）
    fraud_rate = y_train.mean()  # 約 0.00167（去重後）
    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=fraud_rate,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_s)

    # 5. 異常分數（取負號使「越高越可能是盜刷」）與二元預測
    scores = -model.decision_function(X_test_s)
    y_pred = (model.predict(X_test_s) == -1).astype(int)

    print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
    print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
```

> **實務建議**：可先透過 `scores`（連續異常分數）搭配 Precision-Recall 曲線挑選合適門檻，不一定直接綁定 `contamination`；亦可將 `scores` 作為額外特徵輸入監督式模型（Stacking）。
