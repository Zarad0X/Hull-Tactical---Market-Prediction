# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2025-12-01T09:44:37.503970Z","iopub.execute_input":"2025-12-01T09:44:37.504289Z","iopub.status.idle":"2025-12-01T09:44:50.493305Z","shell.execute_reply.started":"2025-12-01T09:44:37.504267Z","shell.execute_reply":"2025-12-01T09:44:50.492552Z"}}
import os
import gc
import random
import warnings
from pathlib import Path
from dataclasses import dataclass
import polars as pl
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, QuantileTransformer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import kaggle_evaluation.default_inference_server

# ==========================================
# 0. Silence Settings (Suppress Warnings)
# ==========================================
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
# Specifically suppress XGBoost device warnings
os.environ['xgboost_log_level'] = '0'

# ==========================================
# 1. Global Configuration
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

# 🔥 Core Adjustment: 490 is the calculated "sweet spot"
# Maximizes returns while avoiding the 1.2x volatility penalty
SIGNAL_MULTIPLIER = 700.0
MIN_SIGNAL = 0.0
MAX_SIGNAL = 2.0

@dataclass(frozen=True)
class RetToSignalParameters:
    signal_multiplier: float = SIGNAL_MULTIPLIER
    min_signal: float = MIN_SIGNAL
    max_signal: float = MAX_SIGNAL

ret_signal_params = RetToSignalParameters()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🖥️ Using device: {device}")

# ==========================================
# 2. Neural Network Definition (DAE + ResNet)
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
            x_noisy = x + torch.randn_like(x) * 0.1
        else:
            x_noisy = x
        latent = self.encoder(x_noisy)
        recon = self.decoder(latent)
        return recon, latent

class GaussianNoise(nn.Module):
    def __init__(self, std=0.05):
        super().__init__()
        self.std = std
        
    def forward(self, x):
        if self.training and self.std > 0:
            return x + torch.randn_like(x) * self.std
        return x

class ResNetBlock(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, x):
        return x + self.block(x)

class ResNet_Predictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.2, num_blocks=2):
        super().__init__()
        self.noise = GaussianNoise(std=0.05)
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU()
        )
        self.res_blocks = nn.Sequential(
            *[ResNetBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.output_layer = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        x = self.noise(x)
        x = self.input_layer(x)
        x = self.res_blocks(x)
        x = self.output_layer(x)
        return x.squeeze()

def train_model_torch(model, X_train, y_train, epochs=20, batch_size=2048, device='cpu', task='regression'):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    if task == 'dae':
        criterion = nn.MSELoss()
        y_tensor = torch.FloatTensor(X_train) 
    else:
        criterion = nn.MSELoss()
        y_tensor = torch.FloatTensor(y_train)
        
    dataset = TensorDataset(torch.FloatTensor(X_train), y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        for batch in dataloader:
            x, y = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            if task == 'dae':
                pred, _ = model(x)
            else:
                pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
    return model

# ==========================================
# 3. Data Processing and Cleaning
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
    base_features = [
        "S2", "E2", "E3", "P9", "S1", "S5", "I2", "P8",
        "P10", "P12", "P13", "V1", "V4", "M1", "M11", "I7", "I9" 
    ]
    vars_to_keep = [c for c in base_features if c in df.columns]
    windows = [5, 22]
    lags = [1, 2, 3]
    has_split = "split_group" in df.columns

    df = df.with_columns([pl.col(col).fill_null(pl.col(col).ewm_mean(com=0.5)) for col in vars_to_keep])

    rsi_exprs, macd_exprs, bb_exprs = [], [], []
    for col in vars_to_keep:
        # RSI
        delta = pl.col(col).diff()
        gain = delta.clip(lower_bound=0)
        loss = delta.clip(upper_bound=0).abs()
        avg_gain = gain.ewm_mean(span=14, adjust=False, min_samples=14)
        avg_loss = loss.ewm_mean(span=14, adjust=False, min_samples=14)
        rsi_norm = ((100 - (100 / (1 + avg_gain / (avg_loss + 1e-9)))) - 50) / 50
        rsi_exprs.append(rsi_norm.alias(f"{col}_rsi_14"))
        # MACD
        ema12 = pl.col(col).ewm_mean(span=12, adjust=False)
        ema26 = pl.col(col).ewm_mean(span=26, adjust=False)
        hist = (ema12 - ema26) - (ema12 - ema26).ewm_mean(span=9, adjust=False)
        macd_exprs.append(hist.alias(f"{col}_macd_hist"))
        # BB
        ma20 = pl.col(col).rolling_mean(window_size=20)
        std20 = pl.col(col).rolling_std(window_size=20)
        bb_pos = (pl.col(col) - ma20) / (2 * std20 + 1e-9)
        bb_exprs.append(bb_pos.alias(f"{col}_bb_pos"))

    return (
        df.with_columns(rsi_exprs + macd_exprs + bb_exprs)
        .with_columns([
            ((pl.col(col) / (pl.col(col).shift(w) + 1e-6)) - 1).clip(-10, 10).alias(f"{col}_roc_{w}d")
            for col in vars_to_keep for w in windows
        ] + [
            pl.col(col).shift(l).alias(f"{col}_lag_{l}d") for col in vars_to_keep for l in lags
        ] + [
            (pl.col(col).rolling_std(window_size=w)).alias(f"{col}_vol_{w}d")
            for col in vars_to_keep for w in windows
        ] + [
            (pl.col("S2") / (pl.col("P13") + 1e-6)).clip(-10, 10).alias("S2_div_P13"),
            (pl.col("S2") * pl.col("V4")).alias("S2_x_V4"),
            (pl.col("I2") - pl.col("I1")).alias("U1") if "I1" in df.columns and "I2" in df.columns else pl.lit(0).alias("U1"),
            (pl.col("M11") / ((pl.col("I2") + pl.col("I9") + pl.col("I7")) / 3 + 1e-6)).clip(-100, 100).alias("U2") 
            if all(c in df.columns for c in ["M11", "I2", "I9", "I7"]) else pl.lit(0).alias("U2"),
        ])
        .with_columns([
            ((pl.col(col) - pl.col(col).rolling_mean(window_size=22)) / (pl.col(col).rolling_std(window_size=22) + 1e-6)).alias(f"{col}_zscore_22d")
            for col in vars_to_keep
        ])
        .select(
            pl.col(["date_id", "target"] + (["split_group"] if has_split else []) + vars_to_keep),
            pl.col("^.*_roc_.*$"), pl.col("^.*_lag_.*$"), pl.col("^.*_vol_.*$"), pl.col("^.*_diff_.*$"), pl.col("^.*_zscore_.*$"),
            pl.col("^.*_rsi_.*$"), pl.col("^.*_macd_.*$"), pl.col("^.*_bb_.*$"),
            pl.col("U1"), pl.col("U2"), pl.col("S2_div_P13"), pl.col("S2_x_V4")
        )
        .fill_null(0) 
    )

# ==========================================
# 4. Execution Flow
# ==========================================
print("🔄 Loading Data...")
raw_train, raw_test = load_train_test_raw()

cols_test_clean = [c for c in raw_test.columns if c != 'is_scored']
common_cols = [c for c in cols_test_clean if c in raw_train.columns]
df_all = pl.concat([
    raw_train.select(common_cols).with_columns(pl.lit("train").alias("split_group")),
    raw_test.select(common_cols).with_columns(pl.lit("test").alias("split_group"))
], how="vertical")

print("🛠️ Generating Features (V10 Final)...")
df_all = create_features(df_all)
print("🧼 Strict Cleaning...")
df_all = clean_data_strict(df_all)

all_cols = [c for c in df_all.columns if c not in ['date_id', 'target', 'split_group']]
drop_cols = [c for c in all_cols if c.startswith('P') and len(c) <= 3]
BASE_FEATURES = [c for c in all_cols if c not in drop_cols]
print(f"✂️ Final Features: {len(BASE_FEATURES)}")

# --- DAE Phase ---
X_all_raw = df_all.select(BASE_FEATURES).to_pandas().values
print("⚗️ RankGauss Normalization...")
qt = QuantileTransformer(output_distribution='normal', random_state=42)
X_all_scaled = qt.fit_transform(X_all_raw)

train_mask = (df_all["split_group"] == "train").to_numpy()

print("🧠 Training DAE...")
dae_model = train_model_torch(DAE(X_all_scaled.shape[1]), X_all_scaled[train_mask], None, task='dae', device=device)

print("🧪 Extracting Latent Features...")
dae_model.eval()
with torch.no_grad():
    _, latent_tensor = dae_model(torch.FloatTensor(X_all_scaled).to(device))
latent_features = latent_tensor.cpu().numpy()

# --- Prepare Datasets ---
train_full = df_all.filter(pl.col("split_group") == "train")
train_full = train_full.join(
    raw_train.select(["date_id", "target"]), on="date_id", how="left", suffix="_raw"
).with_columns(pl.col("target_raw").alias("target")).drop("target_raw")

train_full = train_full.sort("date_id")
split_idx = int(len(train_full) * 0.8)
train_indices = range(0, split_idx)
valid_indices = range(split_idx, len(train_full))

latent_train = latent_features[train_mask]
X_train_np = np.hstack([train_full[train_indices].select(BASE_FEATURES).to_pandas().values, latent_train[train_indices]])
y_train_np = train_full[train_indices].select("target").to_pandas().values.flatten()

X_valid_np = np.hstack([train_full[valid_indices].select(BASE_FEATURES).to_pandas().values, latent_train[valid_indices]])
y_valid_np = train_full[valid_indices].select("target").to_pandas().values.flatten()

# ==========================================
# 5. Model Ensembling
# ==========================================

# Model 1: LightGBM
print("\n🚀 Training LightGBM...")
model_lgb = lgb.LGBMRegressor(
    objective='regression', metric='rmse', boosting_type='gbdt',
    learning_rate=0.01, n_estimators=2000, 
    max_depth=8, num_leaves=127,
    colsample_bytree=0.6, subsample=0.8, reg_alpha=0.5, reg_lambda=0.5,
    verbosity=-1, n_jobs=-1, random_state=42
)
model_lgb.fit(X_train_np, y_train_np, eval_set=[(X_valid_np, y_valid_np)], callbacks=[lgb.early_stopping(100, verbose=False)])
pred_lgb = model_lgb.predict(X_valid_np)

# Model 2: XGBoost
print("🚀 Training XGBoost...")
model_xgb = xgb.XGBRegressor(
    objective='reg:squarederror', eval_metric='rmse',
    learning_rate=0.01, n_estimators=3000,
    max_depth=4, 
    colsample_bytree=0.5, subsample=0.7, 
    early_stopping_rounds=100,
    reg_alpha=1.0, reg_lambda=1.0,
    n_jobs=-1, random_state=42, 
    tree_method='hist', device=device
)
model_xgb.fit(X_train_np, y_train_np, eval_set=[(X_valid_np, y_valid_np)], verbose=False)
pred_xgb = model_xgb.predict(X_valid_np)

# Model 3: ResNet
print("🚀 Training ResNet...")
scaler_ensemble = StandardScaler()
X_train_std = scaler_ensemble.fit_transform(X_train_np)
X_valid_std = scaler_ensemble.transform(X_valid_np)

model_resnet = train_model_torch(
    ResNet_Predictor(X_train_np.shape[1], hidden_dim=256, num_blocks=2), 
    X_train_std, y_train_np, 
    epochs=30, batch_size=1024, device=device, task='regression'
)
model_resnet.eval()
with torch.no_grad():
    pred_resnet = model_resnet(torch.FloatTensor(X_valid_std).to(device)).cpu().numpy()

# --- Blending (Weights Adjusted) ---
print("\n⚗️ Blending Predictions...")
# 🔥 Fine-tune weights: Increase LGBM weight as it is usually the most accurate
pred_final = 0.45 * pred_lgb + 0.35 * pred_xgb + 0.20 * pred_resnet

# --- Local Scoring ---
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

score, p_vol, p_ret = official_metric_local(y_valid_np, pred_final, ret_signal_params)

print("\n" + "="*40)
print(f"🏆 Final Ensemble Score (V10): {score:.4f}")
print(f"📉 Volatility Penalty:        {p_vol:.4f}")
print(f"🐢 Return Penalty:            {p_ret:.4f}")
print("="*40)

# ==========================================
# 6. Inference Service
# ==========================================
def predict(test_df: pl.DataFrame) -> float:
    if 'lagged_forward_returns' in test_df.columns:
        test_df = test_df.rename({'lagged_forward_returns': 'target'})
    if 'target' not in test_df.columns:
        test_df = test_df.with_columns(pl.lit(0.0).alias("target"))

    # 1. Feature Eng
    df_proc = create_features(test_df)
    df_proc = clean_data_strict(df_proc)
    X_base = df_proc.select(BASE_FEATURES).to_pandas().values
    
    # 2. DAE Latent
    X_scaled = qt.transform(X_base)
    X_tensor = torch.FloatTensor(X_scaled).to(device)
    dae_model.eval()
    with torch.no_grad():
        _, latent = dae_model(X_tensor)
    latent_np = latent.cpu().numpy()
    
    # 3. Stack
    X_final = np.hstack([X_base, latent_np])
    
    # 4. Predict Individually
    p_lgb = model_lgb.predict(X_final)[0]
    p_xgb = model_xgb.predict(X_final)[0]
    
    X_final_std = scaler_ensemble.transform(X_final)
    model_resnet.eval()
    with torch.no_grad():
        p_resnet = model_resnet(torch.FloatTensor(X_final_std).to(device)).item()
        
    # 5. Blend (Match Weights above!)
    raw_pred = 0.45* p_lgb + 0.35* p_xgb + 0.2 * p_resnet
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