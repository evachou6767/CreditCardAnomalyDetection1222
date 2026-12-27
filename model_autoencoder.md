# 演算法二：Autoencoder（自編碼器／重建誤差）

> **類型**：半監督式（Semi-supervised）／深度學習重建誤差異常偵測  
> **適用資料**：`creditcard.csv`（284,807 筆、正常交易佔 99.83%）

## 一、核心原理

- 建立「編碼器（Encoder）→ 低維瓶頸層（Bottleneck）→ 解碼器（Decoder）」對稱神經網路。
- **訓練階段只使用正常交易（`Class = 0`）**，最小化輸入與重建輸出之間的均方誤差（MSE）。
- **推論階段**：正常交易能被良好還原（**重建誤差小**）；盜刷交易屬於訓練時沒見過的模式，無法準確還原（**重建誤差大**），藉此偵測異常。

## 二、為何適合本資料集

- 本資料集擁有超過 **28 萬筆正常交易**，非常適合學習正常刷卡行為的流形結構（manifold），而不受盜刷樣本稀少（僅 492 筆）的限制。
- 能捕捉 PCA 特徵（`V1`–`V28`）與衍生時間／金額特徵之間的**非線性互動關係**。
- 面對**新型態（未曾見過）的盜刷手法**時，較監督式模型更具偵測彈性。

## 三、優缺點與關鍵超參數

| 項目 | 說明 |
| --- | --- |
| **優點** | 只需正常樣本訓練、能捕捉非線性特徵關係、具偵測未知異常的能力 |
| **缺點** | 需調校網路架構與門檻、訓練時間較樹模型長、可解釋性較低 |
| **關鍵參數** | 瓶頸層維度（例：`8`–`12`）、`lr`（學習率 `1e-3`）、`epochs`（訓練輪數 `15`–`30`）、`batch_size`（`512`）、門檻值（以驗證集正常交易的 MSE 高分位數如 99.5% 或 PR 曲線決定） |

## 四、環境安裝

```bash
pip install pandas numpy scikit-learn torch
```

## 五、精簡實作程式碼（PyTorch）

```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Linear(12, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 12),
            nn.ReLU(),
            nn.Linear(12, 24),
            nn.ReLU(),
            nn.Linear(24, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def load_and_engineer(path: str = "creditcard.csv") -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    hour = (df["Time"] / 3600.0) % 24.0
    df["log_amount"] = np.log1p(df["Amount"])
    df["is_zero_amount"] = (df["Amount"] == 0).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    return df.drop(columns=["Class", "Time", "Amount"]), df["Class"]


def reconstruction_error(model: nn.Module, X_np: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X_np, dtype=torch.float32, device=device)
        recon = model(x)
        mse = torch.mean((x - recon) ** 2, dim=1)
    return mse.cpu().numpy()


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y = load_and_engineer("creditcard.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # 僅在訓練集擬合 RobustScaler
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 切出訓練集中的「正常交易」進行訓練（另留驗證集挑門檻）
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_s, y_train.to_numpy(), test_size=0.2, stratify=y_train, random_state=42
    )
    X_tr_normal = X_tr[y_tr == 0]

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_normal, dtype=torch.float32)),
        batch_size=512,
        shuffle=True,
    )

    model = Autoencoder(input_dim=X_tr_normal.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in range(1, 21):
        model.train()
        total_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        if epoch % 5 == 0:
            print(f"Epoch {epoch:02d} | Train MSE: {total_loss / len(X_tr_normal):.6f}")

    # 用驗證集挑選 F1 最佳門檻（避免偷看測試集）
    val_err = reconstruction_error(model, X_val, device)
    prec, rec, thresh = precision_recall_curve(y_val, val_err)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_thr = thresh[np.argmax(f1)]

    # 評估測試集
    test_err = reconstruction_error(model, X_test_s, device)
    y_pred = (test_err >= best_thr).astype(int)

    print(f"\nBest Threshold (val F1): {best_thr:.4f}")
    print(f"PR-AUC  : {average_precision_score(y_test, test_err):.4f}")
    print(f"ROC-AUC : {roc_auc_score(y_test, test_err):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
```

> **實務建議**：因為 PCA 欄位存在少數極端大值（如 `V5=-113.74`、`V7=120.59`），訓練損失有時易被極端正常樣本影響；可嘗試將 `MSELoss` 換成 `SmoothL1Loss`（Huber Loss）提升穩定度。
