"""
DS 312 Machine Learning Final Project - Phase 2
Short-Term Tropical Cyclone Intensity and Trajectory Forecasting
Models: Unidirectional LSTM (Baseline) vs. Bidirectional LSTM (Bi-LSTM)
Dataset: NOAA HURDAT2 (1980-2023 Satellite Era)
"""

import os
import math
import urllib.request
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==============================================================================
# 1. CONFIGURATION & REPRODUCIBILITY
# ==============================================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_URL = "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2023-051124.txt"
DATA_PATH = "hurdat2-1851-2023-051124.txt"
FIG_DIR = "figures"
TABLE_DIR = "tables"

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# Sequence & Training Hyperparameters
START_YEAR = 1980
TRAIN_END_YEAR = 2014
VAL_END_YEAR = 2018
LOOKBACK_STEPS = 8      # 8 * 6 hours = 48 hours of history
HORIZON_STEPS = 4       # 4 * 6 hours = 24 hours forecast (6h, 12h, 18h, 24h)
BATCH_SIZE = 64
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 5e-4
EPOCHS = 60
PATIENCE = 12

# IEEE Matplotlib Styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


# ==============================================================================
# 2. DATA ACQUISITION & PARSING
# ==============================================================================
def download_hurdat2(url: str, filepath: str) -> None:
    """Downloads the raw NOAA HURDAT2 text file if not present locally."""
    if not os.path.exists(filepath):
        print(f"Downloading HURDAT2 dataset from {url}...")
        urllib.request.urlretrieve(url, filepath)
        print(f"Saved to {filepath}.")
    else:
        print(f"Using existing dataset at {filepath}.")


def parse_coord(coord_str: str) -> float:
    """Converts NOAA coordinate string (e.g., '28.0N', '94.8W') to signed float."""
    coord_str = coord_str.strip()
    val = float(coord_str[:-1])
    hemi = coord_str[-1].upper()
    if hemi in ("S", "W"):
        val = -val
    return val


def parse_hurdat2(filepath: str, start_year: int = 1980) -> pd.DataFrame:
    """Parses the custom NOAA HURDAT2 text format into a clean DataFrame."""
    records = []
    current_id = None
    current_name = None

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            # Header lines have 3 meaningful fields + trailing empty string
            if len(parts) <= 4:
                current_id = parts[0]
                current_name = parts[1]
            else:
                date_str = parts[0]
                time_str = parts[1]
                year = int(date_str[:4])

                # Filter to satellite era & standard 6-hour synoptic times
                if year < start_year:
                    continue
                if time_str not in ("0000", "0600", "1200", "1800"):
                    continue

                dt = datetime.strptime(date_str + time_str, "%Y%m%d%H%M")
                status = parts[3]
                lat = parse_coord(parts[4])
                lon = parse_coord(parts[5])
                wind = float(parts[6])
                pressure = float(parts[7])

                # Convert NOAA missing value flags to NaN
                if wind <= -99:
                    wind = np.nan
                if pressure <= -999:
                    pressure = np.nan

                records.append({
                    "storm_id": current_id,
                    "name": current_name,
                    "year": year,
                    "datetime": dt,
                    "status": status,
                    "lat": lat,
                    "lon": lon,
                    "wind": wind,
                    "pressure": pressure
                })

    df = pd.DataFrame(records)
    df.sort_values(["storm_id", "datetime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ==============================================================================
# 3. PREPROCESSING & FEATURE ENGINEERING
# ==============================================================================
def preprocess_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values via short-gap linear interpolation per storm,
    drops remaining NaNs, and computes kinematic & seasonal features.
    """
    df = df.copy()

    # Interpolate small gaps (up to 2 consecutive 6-hour steps) within each storm
    for col in ["wind", "pressure"]:
        df[col] = df.groupby("storm_id")[col].transform(
            lambda s: s.interpolate(method="linear", limit=2)
        )

    # Drop any rows still missing core targets
    df.dropna(subset=["lat", "lon", "wind", "pressure"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Compute 6-hour differences (velocity and intensification rate)
    df["time_diff_hr"] = df.groupby("storm_id")["datetime"].diff().dt.total_seconds() / 3600.0
    df["d_lat"] = df.groupby("storm_id")["lat"].diff().fillna(0.0)
    df["d_lon"] = df.groupby("storm_id")["lon"].diff().fillna(0.0)
    df["d_wind"] = df.groupby("storm_id")["wind"].diff().fillna(0.0)
    df["d_pressure"] = df.groupby("storm_id")["pressure"].diff().fillna(0.0)

    # Reset diffs to 0 if there was a time gap > 6 hours
    gap_mask = df["time_diff_hr"] != 6.0
    df.loc[gap_mask, ["d_lat", "d_lon", "d_wind", "d_pressure"]] = 0.0

    # Cyclical seasonality features (Day of Year)
    doy = df["datetime"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    return df


FEATURE_COLS = [
    "lat", "lon", "wind", "pressure",
    "d_lat", "d_lon", "d_wind", "d_pressure",
    "sin_doy", "cos_doy"
]
TARGET_COLS = ["lat", "lon", "wind", "pressure"]


def create_sequences(df: pd.DataFrame, lookback: int, horizon: int):
    """
    Creates contiguous 6-hour sliding windows strictly within each storm.
    Returns X (N, lookback, num_features), y (N, horizon, 4), and metadata.
    """
    X_list, y_list, meta_list = [], [], []
    total_len = lookback + horizon

    for storm_id, group in df.groupby("storm_id"):
        group = group.sort_values("datetime").reset_index(drop=True)
        if len(group) < total_len:
            continue

        times = group["datetime"].values
        feats = group[FEATURE_COLS].values
        targs = group[TARGET_COLS].values
        storm_name = group["name"].iloc[0]
        year = group["year"].iloc[0]

        for i in range(len(group) - total_len + 1):
            # Verify strict 6-hour continuity across the entire window
            window_times = times[i : i + total_len]
            diffs = np.diff(window_times).astype("timedelta64[h]").astype(int)
            if not np.all(diffs == 6):
                continue

            X_list.append(feats[i : i + lookback])
            y_list.append(targs[i + lookback : i + total_len])
            meta_list.append({
                "storm_id": storm_id,
                "name": storm_name,
                "year": year,
                "start_idx": i
            })

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), meta_list


class HurricaneDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ==============================================================================
# 4. PYTORCH MODEL ARCHITECTURE (LSTM & Bi-LSTM)
# ==============================================================================
class HurricaneForecaster(nn.Module):
    """
    Recurrent Encoder-MLP Decoder for multi-step cyclone forecasting.
    Supports unidirectional LSTM (baseline) and Bi-LSTM strictly over the
    historical lookback window to prevent future data leakage.
    """
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        horizon: int,
        output_size: int = 4,
        bidirectional: bool = False,
        dropout: float = 0.2
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.horizon = horizon
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        fc_in_dim = hidden_size * 2 if bidirectional else hidden_size
        self.head = nn.Sequential(
            nn.Linear(fc_in_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, lookback, input_size)
        _, (h_n, _) = self.lstm(x)

        if self.bidirectional:
            # Concatenate final forward state and final backward state from top layer
            context = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            context = h_n[-1]

        out = self.head(context)
        return out.view(-1, self.horizon, self.output_size)


# ==============================================================================
# 5. TRAINING & EVALUATION UTILITIES
# ==============================================================================
def train_model(model, train_loader, val_loader, epochs, lr, patience, model_name):
    model.to(DEVICE)
    criterion = nn.SmoothL1Loss(beta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    print(f"\n--- Training {model_name} on {DEVICE} ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                preds = model(X_b)
                val_losses.append(criterion(preds, y_b).item())

        t_loss = float(np.mean(train_losses))
        v_loss = float(np.mean(val_losses))
        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        scheduler.step(v_loss)

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Train MSE: {t_loss:.4f} | Val MSE: {v_loss:.4f}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}. Best Val MSE: {best_val_loss:.4f}")
            break

    model.load_state_dict(best_state)
    return model, history


def haversine_km(lat1, lon1, lat2, lon2):
    """Computes great-circle distance in kilometers between coordinate arrays."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def evaluate_model(model, test_loader, y_scaler):
    """Runs inference and computes physical-unit metrics per lead time."""
    model.eval()
    preds_list, trues_list = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(DEVICE)
            preds_list.append(model(X_b).cpu().numpy())
            trues_list.append(y_b.numpy())

    preds_scaled = np.concatenate(preds_list, axis=0)
    trues_scaled = np.concatenate(trues_list, axis=0)

    # Inverse transform to physical units (deg, deg, knots, hPa)
    N, H, C = preds_scaled.shape
    preds = y_scaler.inverse_transform(preds_scaled.reshape(-1, C)).reshape(N, H, C)
    trues = y_scaler.inverse_transform(trues_scaled.reshape(-1, C)).reshape(N, H, C)

    metrics = {}
    for h in range(H):
        lead_hr = (h + 1) * 6
        track_err = haversine_km(
            trues[:, h, 0], trues[:, h, 1],
            preds[:, h, 0], preds[:, h, 1]
        )
        wind_rmse = math.sqrt(mean_squared_error(trues[:, h, 2], preds[:, h, 2]))
        wind_mae = mean_absolute_error(trues[:, h, 2], preds[:, h, 2])
        pres_rmse = math.sqrt(mean_squared_error(trues[:, h, 3], preds[:, h, 3]))
        pres_mae = mean_absolute_error(trues[:, h, 3], preds[:, h, 3])

        metrics[lead_hr] = {
            "track_mae_km": float(np.mean(track_err)),
            "wind_rmse_kt": float(wind_rmse),
            "wind_mae_kt": float(wind_mae),
            "pres_rmse_hpa": float(pres_rmse),
            "pres_mae_hpa": float(pres_mae)
        }

    return metrics, preds, trues


# ==============================================================================
# 6. IEEE FIGURE & LATEX TABLE GENERATION
# ==============================================================================
def plot_eda(df: pd.DataFrame):
    """Fig 1: Annual storm counts and Wind-Pressure physical relationship."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

    # Panel A: Storms per year
    storms_per_year = df.groupby("year")["storm_id"].nunique()
    axes[0].bar(storms_per_year.index, storms_per_year.values, color="#2b5c8f", width=0.8)
    axes[0].set_title("(a) Annual Atlantic Cyclones (1980–2023)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Number of Storms")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel B: Wind vs Pressure
    axes[1].scatter(df["pressure"], df["wind"], s=3, alpha=0.25, color="#c0392b")
    axes[1].set_title("(b) Wind Speed vs. Central Pressure")
    axes[1].set_xlabel("Minimum Central Pressure (hPa)")
    axes[1].set_ylabel("Max Sustained Wind (kt)")
    axes[1].invert_xaxis()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_eda_distribution.png"))
    plt.close()


def plot_training_curves(hist_lstm, hist_bilstm):
    """Fig 2: Training and Validation MSE Loss Curves."""
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(hist_lstm["train_loss"], label="LSTM Train", linestyle="--", color="#1f77b4")
    ax.plot(hist_lstm["val_loss"], label="LSTM Val", linewidth=1.8, color="#1f77b4")
    ax.plot(hist_bilstm["train_loss"], label="Bi-LSTM Train", linestyle="--", color="#d62728")
    ax.plot(hist_bilstm["val_loss"], label="Bi-LSTM Val", linewidth=1.8, color="#d62728")
    ax.set_title("Training & Validation Loss Convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized MSE Loss")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_training_curves.png"))
    plt.close()


def plot_error_comparison(metrics_lstm, metrics_bilstm):
    """Fig 3: Multi-horizon error comparison (Track, Wind, Pressure)."""
    leads = [6, 12, 18, 24]
    x = np.arange(len(leads))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

    specs = [
        ("track_mae_km", "Track Error (km)", "(a) Mean Track Error"),
        ("wind_rmse_kt", "Wind RMSE (kt)", "(b) Wind Speed RMSE"),
        ("pres_rmse_hpa", "Pressure RMSE (hPa)", "(c) Central Pressure RMSE")
    ]

    for ax, (key, ylabel, title) in zip(axes, specs):
        v_lstm = [metrics_lstm[l][key] for l in leads]
        v_bi = [metrics_bilstm[l][key] for l in leads]

        ax.bar(x - width / 2, v_lstm, width, label="LSTM", color="#4c72b0")
        ax.bar(x + width / 2, v_bi, width, label="Bi-LSTM", color="#dd8452")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}h" for l in leads])
        ax.set_xlabel("Forecast Lead Time")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    axes[0].legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_error_by_lead_time.png"))
    plt.close()


def plot_sample_storm(meta_test, preds_bilstm, trues_test):
    """Fig 4: Case study of a major test-set storm (Track & 24h Wind Intensity)."""
    # Pick the storm in the test set with the highest peak wind speed
    storm_indices = {}
    for idx, m in enumerate(meta_test):
        sid = m["storm_id"]
        storm_indices.setdefault(sid, []).append(idx)

    best_sid = max(
        storm_indices.keys(),
        key=lambda sid: np.max(trues_test[storm_indices[sid], 0, 2])
    )
    idxs = storm_indices[best_sid]
    storm_name = meta_test[idxs[0]]["name"]
    storm_year = meta_test[idxs[0]]["year"]

    # Extract 6-hour ahead (index 0) and 24-hour ahead (index 3) predictions
    true_lat = trues_test[idxs, 0, 0]
    true_lon = trues_test[idxs, 0, 1]
    pred_lat_6 = preds_bilstm[idxs, 0, 0]
    pred_lon_6 = preds_bilstm[idxs, 0, 1]

    true_wind_24 = trues_test[idxs, 3, 2]
    pred_wind_24 = preds_bilstm[idxs, 3, 2]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))

    axes[0].plot(true_lon, true_lat, "k-o", markersize=3, label="Actual Track")
    axes[0].plot(pred_lon_6, pred_lat_6, "r--x", markersize=3, label="Bi-LSTM (6h Forecast)")
    axes[0].set_title(f"(a) {storm_name} ({storm_year}) Trajectory")
    axes[0].set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    steps = np.arange(len(idxs)) * 6
    axes[1].plot(steps, true_wind_24, "k-", linewidth=1.6, label="Actual Wind")
    axes[1].plot(steps, pred_wind_24, "r--", linewidth=1.6, label="Bi-LSTM (24h Forecast)")
    axes[1].set_title(f"(b) {storm_name} ({storm_year}) Intensity")
    axes[1].set_xlabel("Elapsed Forecast Time (Hours)")
    axes[1].set_ylabel("Max Sustained Wind (kt)")
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_sample_storm_tracks.png"))
    plt.close()


def save_ieee_tables(df, n_train, n_val, n_test, metrics_lstm, metrics_bilstm):
    """Exports ready-to-paste IEEE LaTeX tables for the 4-page paper."""
    tex = []

    # Table I: Dataset Split Summary
    tex.append(r"% TABLE I: DATASET SUMMARY")
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\caption{HURDAT2 Satellite-Era Dataset Splits (1980--2023)}")
    tex.append(r"\begin{center}")
    tex.append(r"\begin{tabular}{|l|c|c|}")
    tex.append(r"\hline")
    tex.append(r"\textbf{Split} & \textbf{Years} & \textbf{Sliding Windows} \\")
    tex.append(r"\hline")
    tex.append(f"Training & {START_YEAR}--{TRAIN_END_YEAR} & {n_train:,} \\\\")
    tex.append(f"Validation & {TRAIN_END_YEAR+1}--{VAL_END_YEAR} & {n_val:,} \\\\")
    tex.append(f"Testing & {VAL_END_YEAR+1}--2023 & {n_test:,} \\\\")
    tex.append(r"\hline")
    tex.append(f"\\textbf{{Total}} & \\textbf{{1980--2023}} & \\textbf{{{n_train+n_val+n_test:,}}} \\\\")
    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"\label{tab:dataset}")
    tex.append(r"\end{center}")
    tex.append(r"\end{table}")
    tex.append("")

    # Table II: Quantitative Results
    tex.append(r"% TABLE II: FORECAST PERFORMANCE COMPARISON")
    tex.append(r"\begin{table*}[htbp]")
    tex.append(r"\caption{Test Set Forecast Performance: Unidirectional LSTM vs. Bi-LSTM (2019--2023)}")
    tex.append(r"\begin{center}")
    tex.append(r"\begin{tabular}{|c|cc|cc|cc|}")
    tex.append(r"\hline")
    tex.append(r"\textbf{Lead} & \multicolumn{2}{c|}{\textbf{Track MAE (km)}} & \multicolumn{2}{c|}{\textbf{Wind RMSE (kt)}} & \multicolumn{2}{c|}{\textbf{Pressure RMSE (hPa)}} \\")
    tex.append(r"\textbf{Time} & \textit{LSTM} & \textit{Bi-LSTM} & \textit{LSTM} & \textit{Bi-LSTM} & \textit{LSTM} & \textit{Bi-LSTM} \\")
    tex.append(r"\hline")

    for l in [6, 12, 18, 24]:
        ml = metrics_lstm[l]
        mb = metrics_bilstm[l]
        tex.append(
            f"{l}h & {ml['track_mae_km']:.1f} & {mb['track_mae_km']:.1f} & "
            f"{ml['wind_rmse_kt']:.2f} & {mb['wind_rmse_kt']:.2f} & "
            f"{ml['pres_rmse_hpa']:.2f} & {mb['pres_rmse_hpa']:.2f} \\\\"
        )

    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"\label{tab:results}")
    tex.append(r"\end{center}")
    tex.append(r"\end{table*}")

    out_path = os.path.join(TABLE_DIR, "ieee_tables.tex")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    print(f"\nSaved IEEE LaTeX tables to {out_path}")


# ==============================================================================
# 7. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    download_hurdat2(DATA_URL, DATA_PATH)
    df_raw = parse_hurdat2(DATA_PATH, start_year=START_YEAR)
    df = preprocess_and_engineer(df_raw)

    print(f"Cleaned Observations (1980-2023): {len(df):,}")
    print(f"Unique Storms: {df['storm_id'].nunique():,}")

    # Generate EDA Figure
    plot_eda(df)

    # Temporal Train / Val / Test Split (prevents data leakage across storms)
    df_train = df[df["year"] <= TRAIN_END_YEAR]
    df_val = df[(df["year"] > TRAIN_END_YEAR) & (df["year"] <= VAL_END_YEAR)]
    df_test = df[df["year"] > VAL_END_YEAR]

    X_train, y_train, _ = create_sequences(df_train, LOOKBACK_STEPS, HORIZON_STEPS)
    X_val, y_val, _ = create_sequences(df_val, LOOKBACK_STEPS, HORIZON_STEPS)
    X_test, y_test, meta_test = create_sequences(df_test, LOOKBACK_STEPS, HORIZON_STEPS)

    print(f"Windows -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    # Fit scalers strictly on Training set
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_s = x_scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val_s = x_scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test_s = x_scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

    y_train_s = y_scaler.fit_transform(y_train.reshape(-1, y_train.shape[-1])).reshape(y_train.shape)
    y_val_s = y_scaler.transform(y_val.reshape(-1, y_val.shape[-1])).reshape(y_val.shape)
    y_test_s = y_scaler.transform(y_test.reshape(-1, y_test.shape[-1])).reshape(y_test.shape)

    train_loader = DataLoader(HurricaneDataset(X_train_s, y_train_s), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(HurricaneDataset(X_val_s, y_val_s), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(HurricaneDataset(X_test_s, y_test_s), batch_size=BATCH_SIZE, shuffle=False)

    # 1. Train Baseline Unidirectional LSTM
    lstm_model = HurricaneForecaster(
        input_size=len(FEATURE_COLS), hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS, horizon=HORIZON_STEPS,
        bidirectional=False, dropout=DROPOUT
    )
    lstm_model, hist_lstm = train_model(
        lstm_model, train_loader, val_loader, EPOCHS, LEARNING_RATE, PATIENCE, "Unidirectional LSTM"
    )

    # 2. Train Bidirectional LSTM (Bi-LSTM)
    bilstm_model = HurricaneForecaster(
        input_size=len(FEATURE_COLS), hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS, horizon=HORIZON_STEPS,
        bidirectional=True, dropout=DROPOUT
    )
    bilstm_model, hist_bilstm = train_model(
        bilstm_model, train_loader, val_loader, EPOCHS, LEARNING_RATE, PATIENCE, "Bidirectional LSTM"
    )

    # Evaluate Both Models
    metrics_lstm, _, _ = evaluate_model(lstm_model, test_loader, y_scaler)
    metrics_bilstm, preds_bilstm, trues_test = evaluate_model(bilstm_model, test_loader, y_scaler)

    print("\n================ TEST SET RESULTS (2019-2023) ================")
    for l in [6, 12, 18, 24]:
        ml, mb = metrics_lstm[l], metrics_bilstm[l]
        print(
            f"Lead {l:2d}h | Track MAE (km): LSTM={ml['track_mae_km']:.1f}, Bi-LSTM={mb['track_mae_km']:.1f} | "
            f"Wind RMSE (kt): LSTM={ml['wind_rmse_kt']:.2f}, Bi-LSTM={mb['wind_rmse_kt']:.2f} | "
            f"Pres RMSE (hPa): LSTM={ml['pres_rmse_hpa']:.2f}, Bi-LSTM={mb['pres_rmse_hpa']:.2f}"
        )

    # Generate All IEEE Figures & LaTeX Tables
    plot_training_curves(hist_lstm, hist_bilstm)
    plot_error_comparison(metrics_lstm, metrics_bilstm)
    plot_sample_storm(meta_test, preds_bilstm, trues_test)
    save_ieee_tables(df, len(X_train), len(X_val), len(X_test), metrics_lstm, metrics_bilstm)

    print(f"\nAll figures saved to ./{FIG_DIR}/ and tables to ./{TABLE_DIR}/")


if __name__ == "__main__":
    main()