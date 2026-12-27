# 演算法三：XGBoost（極端梯度提升樹）

> **類型**：監督式（Supervised）／成本敏感（Cost-Sensitive）梯度提升樹  
> **適用資料**：`creditcard.csv`（284,807 筆、盜刷率 0.1727%、類別比 `1 : 577.88`）

## 一、核心原理

- 以**序列式集成（Boosting）**建立多棵決策樹，每一棵新樹都專門修正前面所有樹的預測殘差。
- 內建一階與二階梯度資訊與 L1/L2 正則化，能有效抑制過擬合。
- 透過 **`scale_pos_weight = 正常筆數 / 盜刷筆數`** 放大少數類別（盜刷）的錯分懲罰，直接處理極端類別不平衡。

## 二、為何適合本資料集

- 本資料集擁有明確且無衝突的歷史標籤（`Class`），在監督式場景下 **XGBoost 通常是表格資料 PR-AUC 表現最佳的基準與上線主力**。
- 樹狀分裂只看特徵排序，**不受 `Amount` 高度右偏或 `V1`–`V28` 極端離群值影響**（可直接保留 EDA 發現的強盜刷訊號）。
- 可直接輸出特徵重要性（Feature Importance），協助驗證 `V14`、`V17`、`V12`、`V10`、`V4`、`V11` 的貢獻度。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | PR-AUC 表現極佳、訓練快速、不需特徵縮放、對離群值穩健、支援特徵重要性解釋 |
| **缺點** | 必須有已標註歷史資料；對全新未知型態的盜刷泛化力受限於訓練標籤 |
| **關鍵參數** | `scale_pos_weight`（處理不平衡，約 `正常數/盜刷數`）、`max_depth`（`4`–`6`）、`learning_rate`（`0.05`）、`subsample` / `colsample_bytree`（`0.8`）、`eval_metric="aucpr"` |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn xgboost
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
from xgboost import XGBClassifier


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

    # 切分 訓練 / 驗證 / 測試（驗證集用於 Early Stopping 與門檻調整）
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    # 3. 計算不平衡權重（僅依訓練集計算）
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=30,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # 4. 在驗證集上找出最佳 F1 門檻（避免偷看測試集）
    val_prob = model.predict_proba(X_val)[:, 1]
    prec, rec, thresh = precision_recall_curve(y_val, val_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 5. 在測試集上評估
    test_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (test_prob >= best_thr).astype(int)

    print(f"scale_pos_weight       : {scale_pos_weight:.2f}")
    print(f"Best Threshold (val F1): {best_thr:.4f}")
    print(f"PR-AUC                 : {average_precision_score(y_test, test_prob):.4f}")
    print(f"ROC-AUC                : {roc_auc_score(y_test, test_prob):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # 6. 前 10 大重要特徵
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 Features:")
    print(imp.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
```

> **實務建議**：正式上線前除了 Stratified 切分，強烈建議再做一次**時間序切分（Day 1 訓練、`Time >= 86400` 的 Day 2 測試）**驗證跨日穩定性，並依實際「漏抓盜刷損失 vs 誤攔正常客訴成本」調整決策門檻。
