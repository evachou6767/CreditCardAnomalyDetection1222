# 演算法九：Random Forest（隨機森林）

> **類型**：監督式（Supervised）／Bagging 並行集成樹  
> **適用資料**：`creditcard.csv`（284,807 筆、盜刷率 0.1727%、類別比 `1 : 577.88`）

## 一、核心原理

- 透過 **Bootstrap 抽樣（Bagging）** 與**隨機特徵子集**，平行建立多棵彼此低相關的決策樹。
- 推論時彙整所有樹的投票／預測機率平均，藉此**大幅降低單棵決策樹的變異數（Variance）與過擬合風險**。
- 使用 **`class_weight="balanced_subsample"`**，在每棵樹的 Bootstrap 樣本內各自依類別比例加權，處理極端不平衡。

## 二、為何適合本資料集

- 與 Boosting 系列（XGBoost、LightGBM 序列修正殘差）不同，Random Forest 採**並行投票機制**，對雜訊標籤與極端值具有極佳的抗干擾能力與穩定度。
- 不需要進行特徵縮放，能直接處理 `V1`–`V28` 的強離群訊號與 `log_amount`／`hour_sin`／`hour_cos` 衍生特徵。
- 預設超參數即有非常穩健的表現，不易因參數小幅變動而崩潰，是非常可靠的監督式對照模型。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 表現穩健、不易過擬合、不需縮放、支援並行加速、易於調參與解釋特徵重要性 |
| **缺點** | 訓練與預測速度較 LightGBM/XGBoost 慢、模型檔案體積較大、極限 PR-AUC 常略遜 Boosting |
| **關鍵參數** | `n_estimators`（樹數，建議 `200`–`300`）、`max_depth`（限制樹深避免過擬合與記憶體膨脹，例：`12`–`16`）、`min_samples_leaf`（`2`–`5`）、`class_weight="balanced_subsample"` |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn
```

## 五、精簡實作程式碼

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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

    # 切分 訓練 / 驗證 / 測試（驗證集用於門檻挑選）
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    # 3. 訓練成本敏感 Random Forest（不需特徵縮放、保留離群值）
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # 4. 在驗證集上找出最佳 F1 門檻（避免偷看測試集）
    val_prob = model.predict_proba(X_val)[:, 1]
    prec, rec, thresh = precision_recall_curve(y_val, val_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 5. 在測試集上評估
    test_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (test_prob >= best_thr).astype(int)

    print(f"Best Threshold (val F1): {best_thr:.4f}")
    print(f"PR-AUC                 : {average_precision_score(y_test, test_prob):.4f}")
    print(f"ROC-AUC                : {roc_auc_score(y_test, test_prob):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # 6. 前 10 大重要特徵
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 Features (Gini importance):")
    print(imp.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
```

> **實務建議**：若希望在 CPU 上更快完成訓練，可調整 `max_samples=0.5` 或先將 `n_estimators` 設為 `100` 確認基準表現後再拉高；此外也能與 `XGBoost`、`LightGBM` 比較 Precision-Recall 曲線。
