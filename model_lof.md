# 演算法四：Local Outlier Factor（LOF，局部離群因子）

> **類型**：半監督式／無監督式／密度型異常偵測（Density-based）  
> **適用資料**：`creditcard.csv`（284,807 筆、盜刷率 0.1727%）

## 一、核心原理

- 計算每個樣本相對於其 $k$ 個最近鄰居的**局部可達密度（Local Reachability Density）**。
- **正常點**：與周圍鄰居的密度相近，LOF 分數接近 `1`。
- **異常點**：所在區域的密度明顯低於鄰居，LOF 分數顯著大於 `1`（在 `scikit-learn` 中，`score_samples` 取負號後數值越高越可能是異常）。

## 二、為何適合本資料集

- 與 Isolation Forest（全域隨機切分）不同，LOF 擅長捕捉**局部區域內的異常交易**（即使數值未必是全體最大/最小，但在周圍交易群中顯得格格不入）。
- 使用 `novelty=True` 模式即可**僅以正常交易（`Class = 0`）擬合**，再對新進交易即時計算異常分數。
- **小提醒**：標準 k-NN 在 28 萬筆高維資料上計算耗時較長，實作上建議先以代表性正常樣本抽樣（例如 `30,000` 筆）建立索引，兼顧偵測效果與執行速度。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 不需盜刷標籤、可偵測局部密度異常、對多群集分佈（不同消費型態）特別有效 |
| **缺點** | 高維與大樣本下推論較慢（記憶體與時間隨訓練集增長）、對 `n_neighbors` 敏感 |
| **關鍵參數** | `n_neighbors`（鄰居數，建議 `20`–`50`）、`novelty=True`（支援預測新資料）、`contamination`（預期異常比例，或改用驗證集 PR 曲線選門檻） |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn
```

## 五、精簡實作程式碼

```python
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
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
    rng = np.random.default_rng(42)
    X, y = load_and_engineer("creditcard.csv")

    # 切分 訓練 / 驗證 / 測試（驗證集用於門檻挑選）
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    # 3. 僅在訓練集擬合 RobustScaler（保留離群值訊號）
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 4. 僅取正常交易並抽樣 30,000 筆（加速 k-NN 建置與推論）
    normal_idx = np.where(y_train.to_numpy() == 0)[0]
    sample_size = min(30_000, len(normal_idx))
    chosen = rng.choice(normal_idx, size=sample_size, replace=False)
    X_tr_normal = X_train_s[chosen]

    model = LocalOutlierFactor(
        n_neighbors=30,
        novelty=True,
        contamination=float(y_train.mean()),
        n_jobs=-1,
    )
    model.fit(X_tr_normal)

    # 5. 取負號使「分數越高越可能是盜刷」，並於驗證集挑選 F1 最佳門檻
    val_scores = -model.score_samples(X_val_s)
    prec, rec, thresh = precision_recall_curve(y_val, val_scores)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 6. 評估測試集
    test_scores = -model.score_samples(X_test_s)
    y_pred = (test_scores >= best_thr).astype(int)

    print(f"Normal Sample Size     : {sample_size:,}")
    print(f"Best Threshold (val F1): {best_thr:.4f}")
    print(f"PR-AUC                 : {average_precision_score(y_test, test_scores):.4f}")
    print(f"ROC-AUC                : {roc_auc_score(y_test, test_scores):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
```

> **實務建議**：因為 LOF 對距離尺度敏感，若希望進一步提升效能與準確度，可只保留 EDA 篩出的高區辨力特徵（如 `V14`, `V12`, `V10`, `V17`, `V11`, `V4`, `V3`, `V16`, `V7`, `V2`, `log_amount`, `hour_sin`, `hour_cos`）降低維度。
