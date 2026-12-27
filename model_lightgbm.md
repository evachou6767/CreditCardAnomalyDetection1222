# 演算法八：LightGBM（輕量梯度提升樹）

> **類型**：監督式（Supervised）／Leaf-wise 直方圖梯度提升樹  
> **適用資料**：`creditcard.csv`（284,807 筆、盜刷率 0.1727%、類別比 `1 : 577.88`）

## 一、核心原理

- 與 XGBoost 的逐層生長（Depth-wise）不同，LightGBM 採用 **Leaf-wise（最佳葉節點優先）** 策略，每次選擇能最大幅降低損失的葉子進行分裂。
- 透過**直方圖演算法（Histogram-based）**離散化連續特徵，大幅降低記憶體使用並加速訓練。
- 利用 **`scale_pos_weight = 正常筆數 / 盜刷筆數`** 加權少數類別，搭配 `metric="average_precision"`（PR-AUC）進行早停（Early Stopping）。

## 二、為何適合本資料集

- 在 28 萬筆、30+ 數值特徵的表格型信用卡盜刷資料上，LightGBM 往往兼具**極快訓練速度**與**頂尖 PR-AUC 表現**，適合與 XGBoost 並列為主力模型或做集成融合（Ensemble）。
- 樹模型不受 `Amount` 高度右偏或 `V1`–`V28` 極端離群值影響，無需額外縮放即可保留所有盜刷極端訊號。
- 支援輸出特徵重要性（Split / Gain），方便核對關鍵特徵 `V14`、`V17`、`V12`、`V10`、`V4`、`V11` 的貢獻。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 訓練速度極快、記憶體消耗低、PR-AUC 表現頂尖、不需特徵縮放、對離群值穩健 |
| **缺點** | 需有已標註資料；若 `num_leaves` 設過大且正樣本稀少（僅 492 筆），可能過擬合 |
| **關鍵參數** | `scale_pos_weight`（類別權重）、`num_leaves`（葉節點數，不平衡小正樣本建議 `15`–`31`）、`min_child_samples`（葉子最小樣本數，建議 `20`–`50`）、`learning_rate`（`0.05`） |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn lightgbm
```

## 五、精簡實作程式碼

```python
import lightgbm as lgb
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

    # 切分 訓練 / 驗證 / 測試（驗證集用於 Early Stopping 與門檻調整）
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    # 3. 計算不平衡權重（僅依訓練集計算）
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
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
    print(f"Best Iteration         : {model.best_iteration_}")
    print(f"Best Threshold (val F1): {best_thr:.4f}")
    print(f"PR-AUC                 : {average_precision_score(y_test, test_prob):.4f}")
    print(f"ROC-AUC                : {roc_auc_score(y_test, test_prob):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # 6. 前 10 大重要特徵
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 Features (split importance):")
    print(imp.head(10).to_string())


if __name__ == "__main__":
    main()
```

> **實務建議**：極端不平衡資料下，直接將 `scale_pos_weight` 設為 `~599` 有時會使梯度過大導致早停不穩；可與 `scale_pos_weight ∈ [10, 50, 100, sqrt(ratio)]` 交叉比較驗證集 PR-AUC，並試著與 XGBoost 預測機率取平均（Blending）。
