# 演算法七：Gaussian Mixture Model（GMM，高斯混合模型）

> **類型**：半監督式（Semi-supervised）／機率密度估計異常偵測（Probabilistic Density）  
> **適用資料**：`creditcard.csv`（284,807 筆、正常交易佔 99.83%）

## 一、核心原理

- 假設正常資料是由 $K$ 個多變量常態分佈（Gaussian Components）混合而成，透過 **EM 演算法（Expectation-Maximization）**估計各群集權重、均值與共變異數矩陣。
- **訓練階段**：僅以正常交易（`Class = 0`）擬合混合機率密度 $p(x)$。
- **推論階段**：計算新樣本的對數機率密度 $\log p(x)$（`score_samples`）；**密度越低（取負號後分數越高）**代表越不符合正常交易分佈，越可能是盜刷。

## 二、為何適合本資料集

- 與樹切分（IF）、重建誤差（AE）、局部鄰居密度（LOF）、邊界（OC-SVM）皆不同，GMM 提供**嚴謹的機率密度分數**，能刻畫多模態的正常刷卡行為（例如日間／夜間、小額／大額不同分群）。
- 本資料集擁有逾 28 萬筆正常樣本，足以穩定估計高維共變異數結構。
- 由於 `V1`–`V28` 彼此高度正交，共變異數估計相對穩定；搭配 `reg_covar=1e-4` 可避免極端值或二元欄位導致奇異矩陣錯誤。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 僅需正常樣本、輸出具統計意義的對數機率密度、能建模多群集正常行為、訓練速度快 |
| **缺點** | 假設各子群呈高斯（橢球）分佈，對重尾（極端峰態）敏感；`n_components` 需調整 |
| **關鍵參數** | `n_components`（高斯群數，例：`3`–`5`，亦可用 BIC 選擇）、`covariance_type`（`"full"` 捕捉特徵相關性，或 `"diag"` 降參加速）、`reg_covar`（正則化常數 `1e-4` 防止數值不穩定） |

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
from sklearn.mixture import GaussianMixture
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

    # 切分 訓練 / 驗證 / 測試（驗證集用於門檻挑選）
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    # 3. 僅在訓練集擬合 RobustScaler，並只取正常交易訓練 GMM
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    X_tr_normal = X_train_s[y_train.to_numpy() == 0]

    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        reg_covar=1e-4,
        max_iter=200,
        random_state=42,
    )
    model.fit(X_tr_normal)

    # 4. score_samples 為對數機率密度，取負號使「越高越可能是盜刷」
    val_scores = -model.score_samples(X_val_s)
    prec, rec, thresh = precision_recall_curve(y_val, val_scores)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 5. 評估測試集
    test_scores = -model.score_samples(X_test_s)
    y_pred = (test_scores >= best_thr).astype(int)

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

> **實務建議**：因為二元欄位 `is_zero_amount` 與常態假設略有差異，可比較「移除 `is_zero_amount`」或將 `n_components` 改為 `1`（單一多元高斯 / 等同馬氏距離 Mahalanobis Distance）與 `3`–`5` 的 PR-AUC 差異。
