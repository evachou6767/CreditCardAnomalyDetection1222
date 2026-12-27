# 演算法五：One-Class SVM（單類支援向量機）

> **類型**：半監督式（Semi-supervised）／核方法邊界型異常偵測（Boundary-based）  
> **適用資料**：`creditcard.csv`（284,807 筆、正常交易佔 99.83%）

## 一、核心原理

- 只使用**正常交易（`Class = 0`）**學習一個能緊密包覆大多數正常樣本的決策邊界（超平面／超球面）。
- 透過 RBF 核函數（Kernel）將資料映射至高維空間，以捕捉非線性邊界；落於邊界外側的新樣本即判定為異常。
- **可擴展加速技巧**：傳統 RBF `OneClassSVM` 時間複雜度約為 $O(n^2)$–$O(n^3)$，在 28 萬筆資料上會極慢；改用 **`Nystroem`（核函數近似）＋ `SGDOneClassSVM`（隨機梯度下降版）** 可將訓練壓縮至數秒內完成。

## 二、為何適合本資料集

- 本資料集擁有極充裕的正常交易樣本（逾 28 萬筆），非常適合刻畫「正常刷卡行為的緊緻邊界」。
- 與 Isolation Forest（樹切分）、Autoencoder（重建誤差）、LOF（局部密度）屬不同幾何機制，非常適合作為集成或模型對比基準。
- 面對與歷史盜刷型態不同的**新型態異常**時，仍可透過偏離正常邊界而觸發警示。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 僅需正常樣本、可學出非線性邊界；搭配 `Nystroem + SGDOneClassSVM` 後訓練極快 |
| **缺點** | 對特徵縮放與 `gamma`/`nu` 相當敏感；核近似會帶來些微隨機誤差 |
| **關鍵參數** | `nu`（允許正常樣本落到邊界外的比例上限，例：`0.01`–`0.05`）、`gamma`（RBF 核寬度，例：`0.01`–`0.05`）、`n_components`（`Nystroem` 映射維度，例：`300`） |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn
```

## 五、精簡實作程式碼

```python
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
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

    # 3. 僅取訓練集中的正常交易進行擬合（Scaler 亦僅在訓練集 fit）
    X_tr_normal = X_train[y_train == 0]

    model = make_pipeline(
        RobustScaler(),
        Nystroem(kernel="rbf", gamma=0.02, n_components=300, random_state=42),
        SGDOneClassSVM(nu=0.02, tol=1e-4, random_state=42),
    )
    model.fit(X_tr_normal)

    # 4. decision_function 越負越異常，取負號使「越高越可能是盜刷」
    val_scores = -model.decision_function(X_val)
    prec, rec, thresh = precision_recall_curve(y_val, val_scores)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 5. 評估測試集
    test_scores = -model.decision_function(X_test)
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

> **實務建議**：因為 PCA 欄位存在少數極端大值，若發現 `gamma=0.02` 邊界過緊或過鬆，可搭配驗證集 PR-AUC 在 `gamma ∈ [0.005, 0.01, 0.02, 0.05]` 與 `nu ∈ [0.01, 0.02, 0.05]` 之間做小型網格搜尋。
