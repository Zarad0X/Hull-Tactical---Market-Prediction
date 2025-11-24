# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Imports

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:21.077333Z","iopub.execute_input":"2025-11-24T15:40:21.078589Z","iopub.status.idle":"2025-11-24T15:40:23.531552Z","shell.execute_reply.started":"2025-11-24T15:40:21.078555Z","shell.execute_reply":"2025-11-24T15:40:23.530449Z"},"jupyter":{"outputs_hidden":false}}
import os
from pathlib import Path
import datetime

from tqdm import tqdm
from dataclasses import dataclass, asdict

import polars as pl 
import numpy as np
from sklearn.linear_model import ElasticNet, ElasticNetCV, LinearRegression
from sklearn.preprocessing import StandardScaler

import kaggle_evaluation.default_inference_server

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Project Directory Structure

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:54:36.114765Z","iopub.execute_input":"2025-11-24T15:54:36.115140Z","iopub.status.idle":"2025-11-24T15:54:36.125023Z","shell.execute_reply.started":"2025-11-24T15:54:36.115114Z","shell.execute_reply":"2025-11-24T15:54:36.124026Z"},"jupyter":{"outputs_hidden":false}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Configurations

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:23.544806Z","iopub.execute_input":"2025-11-24T15:40:23.545158Z","iopub.status.idle":"2025-11-24T15:40:23.570582Z","shell.execute_reply.started":"2025-11-24T15:40:23.545125Z","shell.execute_reply":"2025-11-24T15:40:23.569416Z"},"jupyter":{"outputs_hidden":false}}
# ============ PATHS ============
DATA_PATH: Path = Path('/kaggle/input/hull-tactical-market-prediction/')

# ============ RETURNS TO SIGNAL CONFIGS ============
MIN_SIGNAL: float = 0.0                         # Minimum value for the daily signal 
MAX_SIGNAL: float = 2.0                         # Maximum value for the daily signal 
SIGNAL_MULTIPLIER: float = 400.0                # Multiplier of the OLS market forward excess returns predictions to signal 

# ============ MODEL CONFIGS ============
CV: int = 10                                    # Number of cross validation folds in the model fitting
L1_RATIO: float = 0.5                           # ElasticNet mixing parameter
ALPHAS: np.ndarray = np.logspace(-4, 2, 100)    # Constant that multiplies the penalty terms
MAX_ITER: int = 1000000                         # The maximum number of iterations

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Dataclasses Helpers

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:23.574429Z","iopub.execute_input":"2025-11-24T15:40:23.574738Z","iopub.status.idle":"2025-11-24T15:40:23.602285Z","shell.execute_reply.started":"2025-11-24T15:40:23.574698Z","shell.execute_reply":"2025-11-24T15:40:23.601293Z"},"jupyter":{"outputs_hidden":false}}
@dataclass
class DatasetOutput:
    X_train : pl.DataFrame 
    X_test: pl.DataFrame
    y_train: pl.Series
    y_test: pl.Series
    scaler: StandardScaler

@dataclass 
class ElasticNetParameters:
    l1_ratio : float 
    cv: int
    alphas: np.ndarray 
    max_iter: int 
    
    def __post_init__(self): 
        if self.l1_ratio < 0 or self.l1_ratio > 1: 
            raise ValueError("Wrong initializing value for ElasticNet l1_ratio")
        
@dataclass(frozen=True)
class RetToSignalParameters:
    signal_multiplier: float 
    min_signal : float = MIN_SIGNAL
    max_signal : float = MAX_SIGNAL

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Set the Parameters

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:23.603245Z","iopub.execute_input":"2025-11-24T15:40:23.603603Z","iopub.status.idle":"2025-11-24T15:40:23.625491Z","shell.execute_reply.started":"2025-11-24T15:40:23.603572Z","shell.execute_reply":"2025-11-24T15:40:23.624525Z"},"jupyter":{"outputs_hidden":false}}
ret_signal_params = RetToSignalParameters(
    signal_multiplier= SIGNAL_MULTIPLIER
)

enet_params = ElasticNetParameters(
    l1_ratio = L1_RATIO, 
    cv = CV, 
    alphas = ALPHAS, 
    max_iter = MAX_ITER
)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Dataset Loading/Creating Helper Functions

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:23.626507Z","iopub.execute_input":"2025-11-24T15:40:23.626800Z","iopub.status.idle":"2025-11-24T15:40:23.654398Z","shell.execute_reply.started":"2025-11-24T15:40:23.626777Z","shell.execute_reply":"2025-11-24T15:40:23.653501Z"},"jupyter":{"outputs_hidden":false}}
def load_trainset() -> pl.DataFrame:
    """
    Loads and preprocesses the training dataset.

    Returns:
        pl.DataFrame: The preprocessed training DataFrame.
    """
    return (
        pl.read_csv(DATA_PATH / "train.csv")
        .rename({'market_forward_excess_returns':'target'})
        .with_columns(
            pl.exclude('date_id').cast(pl.Float64, strict=False)
        )
        .head(-10)
    )

def load_testset() -> pl.DataFrame:
    """
    Loads and preprocesses the testing dataset.

    Returns:
        pl.DataFrame: The preprocessed testing DataFrame.
    """
    return (
        pl.read_csv(DATA_PATH / "test.csv")
        .rename({'lagged_forward_returns':'target'})
        .with_columns(
            pl.exclude('date_id').cast(pl.Float64, strict=False)
        )
    )

def create_example_dataset(df: pl.DataFrame) -> pl.DataFrame:
    """
    Creates new features and cleans a DataFrame.

    Args:
        df (pl.DataFrame): The input Polars DataFrame.

    Returns:
        pl.DataFrame: The DataFrame with new features, selected columns, and no null values.
    """
    vars_to_keep: List[str] = [
        "S2", "E2", "E3", "P9", "S1", "S5", "I2", "P8",
        "P10", "P12", "P13", "U1", "U2"
    ]

    return (
        df.with_columns(
            (pl.col("I2") - pl.col("I1")).alias("U1"),
            (pl.col("M11") / ((pl.col("I2") + pl.col("I9") + pl.col("I7")) / 3)).alias("U2")
        )
        .select(["date_id", "target"] + vars_to_keep)
        .with_columns([
            pl.col(col).fill_null(pl.col(col).ewm_mean(com=0.5))
            for col in vars_to_keep
        ])
        .drop_nulls()
    )
    
def join_train_test_dataframes(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    """
    Joins two dataframes by common columns and concatenates them vertically.

    Args:
        train (pl.DataFrame): The training DataFrame.
        test (pl.DataFrame): The testing DataFrame.

    Returns:
        pl.DataFrame: A single DataFrame with vertically stacked data from common columns.
    """
    common_columns: list[str] = [col for col in train.columns if col in test.columns]
    
    return pl.concat([train.select(common_columns), test.select(common_columns)], how="vertical")

def split_dataset(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> DatasetOutput: 
    """
    Splits the data into features (X) and target (y), and scales the features.

    Args:
        train (pl.DataFrame): The processed training DataFrame.
        test (pl.DataFrame): The processed testing DataFrame.
        features (list[str]): List of features to used in model. 

    Returns:
        DatasetOutput: A dataclass containing the scaled feature sets, target series, and the fitted scaler.
    """
    X_train = train.drop(['date_id','target']) 
    y_train = train.get_column('target')
    X_test = test.drop(['date_id','target']) 
    y_test = test.get_column('target')
    
    scaler = StandardScaler() 
    
    X_train_scaled_np = scaler.fit_transform(X_train)
    X_train = pl.from_numpy(X_train_scaled_np, schema=features)
    
    X_test_scaled_np = scaler.transform(X_test)
    X_test = pl.from_numpy(X_test_scaled_np, schema=features)
    
    
    return DatasetOutput(
        X_train = X_train,
        y_train = y_train, 
        X_test = X_test, 
        y_test = y_test,
        scaler = scaler
    )

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Converting Return Prediction to Signal
# 
# Here is an example of a potential function used to convert a prediction based on the market forward excess return to a daily signal position.

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:23.655346Z","iopub.execute_input":"2025-11-24T15:40:23.655639Z","iopub.status.idle":"2025-11-24T15:40:23.682864Z","shell.execute_reply.started":"2025-11-24T15:40:23.655616Z","shell.execute_reply":"2025-11-24T15:40:23.681875Z"},"jupyter":{"outputs_hidden":false}}
def convert_ret_to_signal(
    ret_arr: np.ndarray,
    params: RetToSignalParameters
) -> np.ndarray:
    """
    Converts raw model predictions (expected returns) into a trading signal.

    Args:
        ret_arr (np.ndarray): The array of predicted returns.
        params (RetToSignalParameters): Parameters for scaling and clipping the signal.

    Returns:
        np.ndarray: The resulting trading signal, clipped between min and max values.
    """
    return np.clip(
        ret_arr * params.signal_multiplier + 1, params.min_signal, params.max_signal
    )

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Looking at the Data

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:23.685642Z","iopub.execute_input":"2025-11-24T15:40:23.686030Z","iopub.status.idle":"2025-11-24T15:40:24.110278Z","shell.execute_reply.started":"2025-11-24T15:40:23.685994Z","shell.execute_reply":"2025-11-24T15:40:24.109363Z"},"jupyter":{"outputs_hidden":false}}
train: pl.DataFrame = load_trainset()
test: pl.DataFrame = load_testset() 
print(train.tail(3)) 
print(test.head(3))

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Generating the Train and Test

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:24.111396Z","iopub.execute_input":"2025-11-24T15:40:24.111692Z","iopub.status.idle":"2025-11-24T15:40:24.231791Z","shell.execute_reply.started":"2025-11-24T15:40:24.111671Z","shell.execute_reply":"2025-11-24T15:40:24.230837Z"},"jupyter":{"outputs_hidden":false}}
df: pl.DataFrame = join_train_test_dataframes(train, test)
df = create_example_dataset(df=df) 
train: pl.DataFrame = df.filter(pl.col('date_id').is_in(train.get_column('date_id')))
test: pl.DataFrame = df.filter(pl.col('date_id').is_in(test.get_column('date_id')))

FEATURES: list[str] = [col for col in test.columns if col not in ['date_id', 'target']]

dataset: DatasetOutput = split_dataset(train=train, test=test, features=FEATURES) 

X_train: pl.DataFrame = dataset.X_train
X_test: pl.DataFrame = dataset.X_test
y_train: pl.DataFrame = dataset.y_train
y_test: pl.DataFrame = dataset.y_test
scaler: StandardScaler = dataset.scaler

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Fitting the Model

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:24.232887Z","iopub.execute_input":"2025-11-24T15:40:24.233242Z","iopub.status.idle":"2025-11-24T15:40:24.411191Z","shell.execute_reply.started":"2025-11-24T15:40:24.233215Z","shell.execute_reply":"2025-11-24T15:40:24.409508Z"},"jupyter":{"outputs_hidden":false}}
model_cv: ElasticNetCV = ElasticNetCV(
    **asdict(enet_params)
)
model_cv.fit(X_train, y_train) 
        
# Fit the final model using the best alpha found by cross-validation
model: ElasticNet = ElasticNet(alpha=model_cv.alpha_, l1_ratio=enet_params.l1_ratio) 
model.fit(X_train, y_train)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Prediction Function via Kaggle Server

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:24.412211Z","iopub.execute_input":"2025-11-24T15:40:24.412471Z","iopub.status.idle":"2025-11-24T15:40:24.419341Z","shell.execute_reply.started":"2025-11-24T15:40:24.412449Z","shell.execute_reply":"2025-11-24T15:40:24.418110Z"},"jupyter":{"outputs_hidden":false}}
def predict(test: pl.DataFrame) -> float:
    test = test.rename({'lagged_forward_returns':'target'})
    df: pl.DataFrame = create_example_dataset(test)
    X_test: pl.DataFrame = df.select(FEATURES)
    X_test_scaled_np: np.ndarray = scaler.transform(X_test)
    X_test: pl.DataFrame = pl.from_numpy(X_test_scaled_np, schema=FEATURES)
    raw_pred: float = model.predict(X_test)[0]
    return convert_ret_to_signal(raw_pred, ret_signal_params)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Launch Server

# %% [code] {"execution":{"iopub.status.busy":"2025-11-24T15:40:24.420335Z","iopub.execute_input":"2025-11-24T15:40:24.420577Z","iopub.status.idle":"2025-11-24T15:40:24.738022Z","shell.execute_reply.started":"2025-11-24T15:40:24.420559Z","shell.execute_reply":"2025-11-24T15:40:24.736860Z"},"jupyter":{"outputs_hidden":false}}
inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/hull-tactical-market-prediction/',))

# %% [code] {"jupyter":{"outputs_hidden":false}}
