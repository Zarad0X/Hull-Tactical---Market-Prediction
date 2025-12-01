import os
import gc
import random
from pathlib import Path
from dataclasses import dataclass
import polars as pl
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler, QuantileTransformer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import kaggle_evaluation.default_inference_server

# ==========================================
# 1. 全局配置 (CONFIG)
# ==========================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

seed_everything(42)

if os.getenv('KAGGLE_KERNEL_RUN_TYPE'):
    DATA_PATH = Path('/kaggle/input/hull-tactical-market-prediction/')
else:
    DATA_PATH = Path('data')

# 策略参数
SIGNAL_MULTIPLIER = 700.0  # 激进设定
MIN_SIGNAL = 0.0
MAX_SIGNAL = 2.0

@dataclass(frozen=True)
class RetToSignalParameters:
    signal_multiplier: float = SIGNAL_MULTIPLIER
    min_signal: float = MIN_SIGNAL
    max_signal: float = MAX_SIGNAL

ret_signal_params = RetToSignalParameters()

# ==========================================
# 2. 神经网络: Denoising Autoencoder (DAE)
# ==========================================
class DAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(), 
            nn.Linear(hidden_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.SiLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
    def forward(self, x):
        if self.training:
            noise = torch.randn_like(x) * 0.1
            x_noisy = x + noise
        else:
            x_noisy = x
        latent = self.encoder(x_noisy)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

def train_dae(X_train, input_dim, epochs=30, batch_size=1024, device='cpu'):
    model = DAE(input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()
    dataset = TensorDataset(torch.FloatTensor(X_train))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    print(f"🧠 Training DAE (Autoencoder) on {device}...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            recon, _ = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    return model

def get_latent_features(model, X, device='cpu'):
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X).to(device)
        _, latent = model(X_tensor)
    return latent.cpu().numpy()

# ==========================================
# 3. 数据处理与强力清洗
# ==========================================
def load_train_test_raw() -> (pl.DataFrame, pl.DataFrame):
    print("⏳ Loading train.csv...")
    train = pl.read_csv(DATA_PATH / "train.csv")
    cols = [c for c in train.columns if c != 'date_id']
    train = train.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
    if "market_forward_excess_returns" in train.columns:
        train = train.rename({'market_forward_excess_returns': 'target'})

    print("⏳ Loading test.csv...")
    test = pl.read_csv(DATA_PATH / "test.csv")
    cols_test = [c for c in test.columns if c != 'date_id']
    test = test.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in cols_test])
    
    if "lagged_forward_returns" in test.columns:
        test = test.rename({'lagged_forward_returns': 'target'})
    elif "target" not in test.columns:
        test = test.with_columns(pl.lit(0.0).alias("target"))
    return train, test

def clean_data_strict(df: pl.DataFrame) -> pl.DataFrame:
    """🧹 强力清洗: 去除 Inf, NaN, Outliers"""
    numeric_cols = [col for col, dtype in zip(df.columns, df.dtypes) if dtype in [pl.Float64, pl.Float32]]
    clean_exprs = []
    for col in numeric_cols:
        expr = pl.col(col).map_elements(lambda x: None if x == float('inf') or x == float('-inf') else x, return_dtype=pl.Float64)
        expr = expr.fill_null(0.0)
        if col != 'date_id': expr = expr.clip(-1000, 1000)
        clean_exprs.append(expr.alias(col))
    
    other_cols = [pl.col(c) for c in df.columns if c not in numeric_cols]
    return df.select(other_cols + clean_exprs)

def create_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    🔥 V6 特征工程: ROC + DAE + Technical Indicators (RSI, MACD, BB)
    """
    # 基础特征池
    base_features = [
        "S2", "E2", "E3", "P9", "S1", "S5", "I2", "P8",
        "P10", "P12", "P13", "V1", "V4", "M1", "M11", "I7", "I9" 
    ]
    vars_to_keep = [c for c in base_features if c in df.columns]
    windows = [5, 22]
    lags = [1, 2, 3]
    has_split = "split_group" in df.columns

    # 预计算一些基础列，方便后续计算指标
    df = df.with_columns([pl.col(col).fill_null(pl.col(col).ewm_mean(com=0.5)) for col in vars_to_keep])

    # === 1. 手搓 RSI (相对强弱指标) ===
    # 逻辑: 计算涨跌幅 -> 分离涨跌 -> 移动平均 -> RSI公式
    rsi_exprs = []
    for col in vars_to_keep:
        # 计算差分
        delta = pl.col(col).diff()
        # 分离涨跌
        gain = delta.clip(lower_bound=0)
        loss = delta.clip(upper_bound=0).abs()
        # 计算 14日 RSI (经典参数)
        avg_gain = gain.ewm_mean(span=14, adjust=False, min_periods=14)
        avg_loss = loss.ewm_mean(span=14, adjust=False, min_periods=14)
        rs = avg_gain / (avg_loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        # 归一化 RSI 到 -1~1 之间方便模型学习 (原始是 0~100)
        rsi_norm = (rsi - 50) / 50
        rsi_exprs.append(rsi_norm.alias(f"{col}_rsi_14"))

    # === 2. 手搓 MACD (异同移动平均线) ===
    # 逻辑: 12日EMA - 26日EMA
    macd_exprs = []
    for col in vars_to_keep:
        ema12 = pl.col(col).ewm_mean(span=12, adjust=False)
        ema26 = pl.col(col).ewm_mean(span=26, adjust=False)
        macd = ema12 - ema26
        # Signal 线通常是 MACD 的 9日 EMA，我们算出差值 (Histogram)
        signal = macd.ewm_mean(span=9, adjust=False)
        hist = macd - signal
        macd_exprs.append(hist.alias(f"{col}_macd_hist"))

    # === 3. 手搓布林带 (Bollinger Bands) 位置 ===
    # 逻辑: (当前值 - 20日均线) / (2 * 20日标准差)
    bb_exprs = []
    for col in vars_to_keep:
        ma20 = pl.col(col).rolling_mean(window_size=20)
        std20 = pl.col(col).rolling_std(window_size=20)
        # BB%B 指标的变体: 衡量当前价格在布林带中的相对位置
        bb_pos = (pl.col(col) - ma20) / (2 * std20 + 1e-9)
        bb_exprs.append(bb_pos.alias(f"{col}_bb_pos"))

    # === 4. 组装所有特征 ===
    return (
        df
        .with_columns(
            rsi_exprs + macd_exprs + bb_exprs # 加入新指标
        )
        .with_columns([
            # ROC (趋势)
            ((pl.col(col) / (pl.col(col).shift(w) + 1e-6)) - 1).clip(-10, 10).alias(f"{col}_roc_{w}d")
            for col in vars_to_keep for w in windows
        ] + [
            # Lags (短期记忆)
            pl.col(col).shift(l).alias(f"{col}_lag_{l}d")
            for col in vars_to_keep for l in lags
        ] + [
            # Volatility (波动)
            (pl.col(col).rolling_std(window_size=w)).alias(f"{col}_vol_{w}d")
            for col in vars_to_keep for w in windows
        ] + [
            # Interaction
            (pl.col("S2") / (pl.col("P13") + 1e-6)).clip(-10, 10).alias("S2_div_P13"),
            (pl.col("S2") * pl.col("V4")).alias("S2_x_V4"),
            (pl.col("I2") - pl.col("I1")).alias("U1") if "I1" in df.columns and "I2" in df.columns else pl.lit(0).alias("U1"),
            
            # U2 宏观估值
            (pl.col("M11") / ((pl.col("I2") + pl.col("I9") + pl.col("I7")) / 3 + 1e-6)).clip(-100, 100).alias("U2") 
            if all(c in df.columns for c in ["M11", "I2", "I9", "I7"]) else pl.lit(0).alias("U2"),
        ])
        .with_columns([
            ((pl.col(col) - pl.col(col).rolling_mean(window_size=22)) / (pl.col(col).rolling_std(window_size=22) + 1e-6)).alias(f"{col}_zscore_22d")
            for col in vars_to_keep
        ])
        # --- 使用 Regex 暴力全选 ---
        .select(
            pl.col(["date_id", "target"] + (["split_group"] if has_split else []) + vars_to_keep),
            pl.col("^.*_roc_.*$"),      
            pl.col("^.*_lag_.*$"),      
            pl.col("^.*_vol_.*$"),      
            pl.col("^.*_diff_.*$"),     
            pl.col("^.*_zscore_.*$"),
            # 🔥 新增指标选择
            pl.col("^.*_rsi_.*$"),
            pl.col("^.*_macd_.*$"),
            pl.col("^.*_bb_.*$"),
            pl.col("U1"), pl.col("U2"),
            pl.col("S2_div_P13"), pl.col("S2_x_V4")
        )
        .fill_null(0) 
    )

# ==========================================
# 4. 执行流程 (Main Pipeline)
# ==========================================
print("🔄 Loading Data...")
raw_train, raw_test = load_train_test_raw()

cols_test_clean = [c for c in raw_test.columns if c != 'is_scored']
common_cols = [c for c in cols_test_clean if c in raw_train.columns]
df_all = pl.concat([
    raw_train.select(common_cols).with_columns(pl.lit("train").alias("split_group")),
    raw_test.select(common_cols).with_columns(pl.lit("test").alias("split_group"))
], how="vertical")

print("🛠️ Generating Features (V5)...")
df_all = create_features(df_all)

print("🧼 Applying Strict Data Cleaning...")
df_all = clean_data_strict(df_all)

# --- 特征剪枝 ---
all_cols = [c for c in df_all.columns if c not in ['date_id', 'target', 'split_group']]
# 剔除 Raw Price (防止过拟合)
drop_cols = [c for c in all_cols if c.startswith('P') and len(c) <= 3]
BASE_FEATURES = [c for c in all_cols if c not in drop_cols]
print(f"✂️ Features after pruning: {len(BASE_FEATURES)}")

# ==========================================
# 🔥 DAE 训练与特征提取
# ==========================================
X_all_raw = df_all.select(BASE_FEATURES).to_pandas().values
print("⚗️ RankGauss Normalization...")
qt = QuantileTransformer(output_distribution='normal', random_state=42)
X_all_scaled = qt.fit_transform(X_all_raw)

train_mask = (df_all["split_group"] == "train").to_numpy()
X_train_dae = X_all_scaled[train_mask]

device = 'cuda' if torch.cuda.is_available() else 'cpu'
dae_model = train_dae(X_train_dae, input_dim=X_train_dae.shape[1], device=device)

print("🧪 Extracting Latent Features...")
latent_features = get_latent_features(dae_model, X_all_scaled, device=device)
print(f"✅ Generated {latent_features.shape[1]} Latent Features")

# ==========================================
# 5. LightGBM 训练
# ==========================================
train_full = df_all.filter(pl.col("split_group") == "train")
train_full = train_full.join(
    raw_train.select(["date_id", "target"]), on="date_id", how="left", suffix="_raw"
).with_columns(pl.col("target_raw").alias("target")).drop("target_raw")

train_full = train_full.sort("date_id")
split_idx = int(len(train_full) * 0.8)
train_indices = range(0, split_idx)
valid_indices = range(split_idx, len(train_full))

# 拼接: [原始特征, 隐变量特征]
latent_train_full = latent_features[train_mask]
X_train_final = np.hstack([
    train_full[train_indices].select(BASE_FEATURES).to_pandas().values,
    latent_train_full[train_indices]
])
y_train = train_full[train_indices].select("target").to_pandas().values.flatten()

X_valid_final = np.hstack([
    train_full[valid_indices].select(BASE_FEATURES).to_pandas().values,
    latent_train_full[valid_indices]
])
y_valid = train_full[valid_indices].select("target").to_pandas().values.flatten()

print(f"\n🚀 Training LightGBM on {X_train_final.shape[1]} Features...")

lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.01,
    "n_estimators": 2000,
    "max_depth": 6,
    "num_leaves": 40,
    "colsample_bytree": 0.6,
    "subsample": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 0.5,
    "verbosity": -1,
    "n_jobs": -1,
    "random_state": 42
}

model = lgb.LGBMRegressor(**lgb_params)
model.fit(
    X_train_final, y_train,
    eval_set=[(X_valid_final, y_valid)],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)]
)

# --- 本地评分 ---
def official_metric_local(y_true, y_pred, params):
    position = np.clip(y_pred * params.signal_multiplier + 1, params.min_signal, params.max_signal)
    strategy_returns = position * y_true
    mean_ret = np.mean(strategy_returns)
    std_ret = np.std(strategy_returns, ddof=1)
    if std_ret == 0: return 0.0, 0.0, 0.0
    sharpe = (mean_ret / std_ret) * np.sqrt(252)
    
    mkt_std = np.std(y_true, ddof=1)
    mkt_vol = mkt_std * np.sqrt(252) * 100
    strat_vol = std_ret * np.sqrt(252) * 100
    vol_penalty = 1 + max(0, strat_vol/mkt_vol - 1.2) if mkt_vol > 0 else 1
    
    mkt_mean = np.mean(y_true)
    return_gap = max(0, (mkt_mean - mean_ret) * 100 * 252)
    return_penalty = 1 + (return_gap**2) / 100
    return sharpe / (vol_penalty * return_penalty), vol_penalty, return_penalty

def convert_ret_to_signal(ret_arr: np.ndarray, params: RetToSignalParameters) -> np.ndarray:
    return np.clip(ret_arr * params.signal_multiplier + 1, params.min_signal, params.max_signal)

valid_pred = model.predict(X_valid_final)
score, p_vol, p_ret = official_metric_local(y_valid, valid_pred, ret_signal_params)

print("\n" + "="*40)
print(f"🏆 Final Score (V5 Hybrid): {score:.4f}")
print(f"📉 Volatility Penalty:      {p_vol:.4f}")
print(f"🐢 Return Penalty:          {p_ret:.4f}")
print("="*40)

# ==========================================
# 6. 推理服务
# ==========================================
def predict(test_df: pl.DataFrame) -> float:
    if 'lagged_forward_returns' in test_df.columns:
        test_df = test_df.rename({'lagged_forward_returns': 'target'})
    if 'target' not in test_df.columns:
        test_df = test_df.with_columns(pl.lit(0.0).alias("target"))

    # 1. 特征工程
    df_proc = create_features(test_df)
    
    # 2. 清洗 (关键!)
    df_proc = clean_data_strict(df_proc)
    
    # 3. 准备输入
    X_base = df_proc.select(BASE_FEATURES).to_pandas().values
    
    # 4. DAE
    X_scaled = qt.transform(X_base)
    X_tensor = torch.FloatTensor(X_scaled).to(device)
    dae_model.eval()
    with torch.no_grad():
        _, latent = dae_model(X_tensor)
    latent_np = latent.cpu().numpy()
    
    # 5. 拼接与预测
    X_final = np.hstack([X_base, latent_np])
    raw_pred = model.predict(X_final)[0]
    return convert_ret_to_signal(raw_pred, ret_signal_params)

inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    local_dir = str(DATA_PATH.resolve())
    if (DATA_PATH / "test.csv").exists():
        inference_server.run_local_gateway((local_dir,))
    else:
        print("⚠️ Local test.csv not found, skipping server start.")