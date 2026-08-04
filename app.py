"""
Short-term hourly load forecasting.

Three models are available: a CNN-LSTM hybrid, a BiLSTM with attention, and a
plain BiLSTM baseline. Forecasts run against live weather from Open-Meteo,
with a fallback weather generator once the API's 16 day horizon runs out, and
a 52 week lookback to bridge any gap between the history and the forecast
window.

The bundled history and the fitted scalers are demo data from
generate_demo_data.py. The metrics and plots on the evaluation tab come from
the original training run on real data, so they aren't comparable to what the
interactive forecast produces here.
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from datetime import timedelta, datetime
import warnings
import os
import json
import pickle
import matplotlib.pyplot as plt
import requests
from typing import Optional, Tuple, Dict
import seaborn as sns

warnings.filterwarnings("ignore")

# --- Configuration and Hyperparameters ---
DATA_FILE = "selected_final_features.xlsx"
TARGET_COLUMN = 'demand'
SEQUENCE_LENGTH = 24 * 7 
DEVICE = torch.device("cpu")

# Dhaka Coordinates for Open-Meteo API
DHAKA_LATITUDE = 23.81
DHAKA_LONGITUDE = 90.41

# Feature definitions
KNOWN_EXOGENOUS_FEATURES = [
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'day_of_week', 'holiday'
]
EXTERNAL_EXOGENOUS_FEATURES = ['heat_index_sq']
LAGGED_DEMAND_FEATURES = [
    'short_lag1', 'short_lag2', 'short_lag3', 'short_lag4', 'short_lag5',
    'daily_lag23', 'daily_lag24', 'daily_lag25',
    'weekly_lag167', 'weekly_lag168', 'weekly_lag169',
    'roll_mean_3', 'roll_mean_6'
]
ALL_FEATURES = KNOWN_EXOGENOUS_FEATURES + EXTERNAL_EXOGENOUS_FEATURES + LAGGED_DEMAND_FEATURES + [TARGET_COLUMN]

# --- Model Configuration ---
MODEL_CONFIGS = {
    "CNN-LSTM Hybrid": {
        "path": "saved_models/best_cnn_lstm_model.pth",
        "config_path": "saved_models/best_cnn_lstm_model_config.json",
        "scaler_path": "saved_models/best_cnn_lstm_model_scaler.pkl",
        "eval_img": "saved_models/CNN_LSTM_eval.png", 
        "train_img": "saved_models/CNN_LSTM_train.png",
        "arch_name": "1D CNN + LSTM",
        "static_metrics": {
            "MAPE": "2.17%",
            "R2": "0.9752",
            "Units": "64 (LSTM Hidden)",
            "Layers": "2 (LSTM Layers)",
            "CNN Config": "64 Filters / 3 Kernel"
        },
        "Class": "CNN_LSTM_Forecast",
        "description": "Combines 1D CNN for feature extraction with LSTM for temporal modeling"
    },
    "Enhanced BiLSTM + Attention": {
        "path": "saved_models/at_bilstm_model.pth",
        "config_path": "saved_models/at_bilstm_model_config.json",
        "scaler_path": "saved_models/at_bilstm_model_scaler.pkl",
        "eval_img": "saved_models/at_bilstm_eval.png",
        "train_img": "saved_models/at_bilstm_train.png",
        "arch_name": "BiLSTM + Attention + Residual",
        "static_metrics": {
            "MAPE": "2.13%",
            "R2": "0.9774",
            "Units": "64 (BiLSTM Hidden)",
            "Layers": "3 (BiLSTM Layers)",
            "CNN Config": "N/A (LSTM Only)"
        },
        "Class": "EnhancedBiLSTMForecast",
        "description": "Bidirectional LSTM with attention mechanism for improved accuracy"
    },
    "Pure BiLSTM (Baseline)": {
        "path": "saved_models/best_bilstm_model.pth",
        "config_path": "saved_models/best_bilstm_model_config.json",
        "scaler_path": "saved_models/best_bilstm_model_scaler.pkl",
        "eval_img": "saved_models/pure_bilstm_eval.png",
        "train_img": "saved_models/pure_bilstm_train.png",
        "arch_name": "Standard BiLSTM (Last Output)",
        "static_metrics": {
            "MAPE": "2.98%",
            "R2": "0.985",
            "Units": "64 (BiLSTM Hidden)",
            "Layers": "2 (BiLSTM Layers)",
            "CNN Config": "N/A (LSTM Only)"
        },
        "Class": "BiLSTMForecast",
        "description": "Baseline bidirectional LSTM model for comparison"
    }
}

# --- PyTorch Model Definitions ---

class AttentionLayer(nn.Module):
    """Attention mechanism to focus on important time steps"""
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_size * 2, 1)

    def forward(self, lstm_output):
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(attention_weights * lstm_output, dim=1)
        return context, attention_weights

class BiLSTMForecast(nn.Module):
    """Pure Bidirectional LSTM Model"""
    def __init__(self, input_size, hidden_size, num_layers, seq_len=SEQUENCE_LENGTH, output_size=1, dropout=0.2):
        super(BiLSTMForecast, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_len = seq_len
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.dropout_fc = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(DEVICE)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(DEVICE)
        lstm_out, _ = self.lstm(x, (h0, c0))
        last_time_step_output = lstm_out[:, -1, :]
        out = self.dropout_fc(self.relu(last_time_step_output))
        out = self.fc(out)
        return out

class EnhancedBiLSTMForecast(nn.Module):
    """Enhanced Bidirectional LSTM with Attention and Residual Connections"""
    def __init__(self, input_size, hidden_size, num_layers, seq_len=SEQUENCE_LENGTH, output_size=1, dropout=0.3):
        super(EnhancedBiLSTMForecast, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_len = seq_len
        
        # Use input_size directly for BatchNorm to match the saved model
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.input_bn = nn.BatchNorm1d(hidden_size)
        
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = AttentionLayer(hidden_size)
        
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)

    def forward(self, x):
        batch_size = x.size(0)
        # Input projection
        x_proj = self.input_proj(x)  # (batch_size, seq_len, hidden_size)
        
        # BatchNorm expects (N, C, L), so permute to (batch_size, hidden_size, seq_len)
        x_proj = x_proj.permute(0, 2, 1)
        x_proj = self.input_bn(x_proj)
        x_proj = self.relu(x_proj)
        x_proj = x_proj.permute(0, 2, 1)  # Back to (batch_size, seq_len, hidden_size)
        
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(DEVICE)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size).to(DEVICE)
        lstm_out, _ = self.lstm(x_proj, (h0, c0))
        
        context, _ = self.attention(lstm_out)
        
        # Fully connected layers with BatchNorm
        out = self.fc1(context) # (batch_size, hidden_size)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out) # (batch_size, hidden_size // 2)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.fc3(out)
        
        return out

class CNN_LSTM_Forecast(nn.Module):
    """1D CNN-LSTM Hybrid Model for Time Series Forecasting"""
    def __init__(self, input_size, seq_len, hidden_size, num_layers, output_size=1, dropout=0.2, cnn_filters=64, kernel_size=3, pool_size=2):
        super(CNN_LSTM_Forecast, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.cnn_filters = cnn_filters
        self.pool_size = pool_size
        self.seq_len = seq_len
        
        self.conv1 = nn.Conv1d(
            in_channels=input_size,
            out_channels=cnn_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)
        self.dropout_cnn = nn.Dropout(dropout)
        
        self.lstm_seq_len = int(np.floor((seq_len - pool_size) / pool_size) + 1)
        
        self.lstm = nn.LSTM(
            cnn_filters, hidden_size, num_layers,
            batch_first=True, bidirectional=False,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc1 = nn.Linear(self.lstm_seq_len * hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.dropout_fc = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size = x.size(0)
        x_cnn = x.permute(0, 2, 1)
        out = self.conv1(x_cnn)
        out = self.relu(out)
        out = self.pool(out)
        out = self.dropout_cnn(out)
        
        x_lstm = out.permute(0, 2, 1)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(DEVICE)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(DEVICE)
        lstm_out, _ = self.lstm(x_lstm, (h0, c0))
        
        out = lstm_out.reshape(batch_size, -1)
        out = self.dropout_fc(self.relu(self.fc1(out)))
        out = self.fc2(out)
        return out

# --- Utility Functions ---

@st.cache_data
def load_historical_data():
    """Load and return the raw historical DataFrame."""
    try:
        df = pd.read_excel(DATA_FILE)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.set_index('datetime').sort_index()
        df = df[[col for col in ALL_FEATURES if col in df.columns]]
        # Whole-number columns are read back as int64, which makes the
        # forecast loop fail when it writes a float prediction into them.
        return df.astype('float64')
    except FileNotFoundError:
        st.error(f"Historical data file'{DATA_FILE}'not found.")
        return None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_resource
def load_model_artifacts(model_type):
    """Load the trained model, scaler, and config for a specific model type."""
    config = MODEL_CONFIGS[model_type]
    
    if not os.path.exists(config['path']):
        st.error(f"Model file'{config['path']}'not found. Please train and save the model first.")
        return None, None, None

    try:
        with open(config['config_path'], 'r') as f:
            model_params = json.load(f)
    except Exception as e:
        st.error(f"Error loading config file: {e}")
        return None, None, None

    try:
        if config['Class'] == "CNN_LSTM_Forecast":
            model = CNN_LSTM_Forecast(
                input_size=model_params['input_size'],
                seq_len=model_params['sequence_length'],
                hidden_size=model_params['hidden_size'],
                num_layers=model_params['num_layers'],
                dropout=model_params.get('dropout', 0.2),
                cnn_filters=model_params.get('cnn_filters', 64),
                kernel_size=model_params.get('kernel_size', 3),
                pool_size=model_params.get('pool_size', 2)
            ).to(DEVICE)
        
        elif config['Class'] == "EnhancedBiLSTMForecast":
            # For EnhancedBiLSTMForecast, we need to handle the size mismatch
            model = EnhancedBiLSTMForecast(
                input_size=model_params['input_size'],
                hidden_size=model_params['hidden_size'],
                num_layers=model_params['num_layers'],
                seq_len=model_params['sequence_length'],
                dropout=model_params.get('dropout', 0.3)
            ).to(DEVICE)

        elif config['Class'] == "BiLSTMForecast":
            model = BiLSTMForecast(
                input_size=model_params['input_size'],
                hidden_size=model_params['hidden_size'],
                num_layers=model_params['num_layers'],
                seq_len=model_params['sequence_length'],
                dropout=model_params.get('dropout', 0.2)
            ).to(DEVICE)

    except Exception as e:
        st.error(f"Error instantiating model class: {e}")
        return None, None, None

    try:
        checkpoint = torch.load(config['path'], map_location=DEVICE)
        state_dict = checkpoint['model_state_dict']
        
        # Enhanced model loading with size mismatch handling
        if config['Class'] == "EnhancedBiLSTMForecast":
            # Get the current model's state dict
            model_state_dict = model.state_dict()
            
            # Filter out incompatible layers
            filtered_state_dict = {}
            for key, value in state_dict.items():
                if key in model_state_dict:
                    if model_state_dict[key].shape == value.shape:
                        filtered_state_dict[key] = value
                    else:
                        st.warning(f"Skipping parameter'{key}'due to size mismatch:"
                                 f"loaded {value.shape}, expected {model_state_dict[key].shape}")
                        # Use the current model's initialized weights for mismatched parameters
                        filtered_state_dict[key] = model_state_dict[key]
                else:
                    st.warning(f"Skipping parameter'{key}'not found in current model")
            
            # Load the filtered state dict
            model.load_state_dict(filtered_state_dict, strict=False)
            st.success("Model loaded with incompatible parameters skipped")
        else:
            model.load_state_dict(state_dict, strict=True)
            
        model.eval()
        
    except Exception as e:
        st.error(f"Error loading model state: {e}")
        return None, None, None

    try:
        with open(config['scaler_path'], 'rb') as f:
            scaler = pickle.load(f)
    except Exception as e:
        st.error(f"Error loading scaler: {e}")
        return model, None, None

    return model, scaler, model_params

def calculate_heat_index_sq(temp_c, humidity):
    """Calculate squared heat index from temperature and humidity"""
    temp_f = temp_c * 9/5 + 32
    c1, c2, c3 = -42.379, 2.04901523, 10.14333127
    c4, c5, c6 = -0.22475541, -6.83783e-3, -5.481717e-2
    c7, c8, c9 = 1.22874e-3, 8.5282e-4, -1.99e-6
    
    hi_f = (c1 + c2*temp_f + c3*humidity + c4*temp_f*humidity +
            c5*temp_f**2 + c6*humidity**2 + c7*temp_f**2*humidity +
            c8*temp_f*humidity**2 + c9*temp_f**2*humidity**2)
    
    hi_c = (hi_f - 32) * 5/9
    return hi_c**2

def inverse_scale_demand(scaled_value, scaler):
    """
    Convert scaled demand value back to original scale.
    CRITICAL: Must use the scaler's actual min/max for the demand column directly.
    """
    target_idx = ALL_FEATURES.index(TARGET_COLUMN)
    
    # Get the min and max values used during scaling for the demand column
    data_min = scaler.data_min_[target_idx]
    data_max = scaler.data_max_[target_idx]
    
    # MinMaxScaler formula: X_scaled = (X - X_min) / (X_max - X_min)
    # Inverse: X = X_scaled * (X_max - X_min) + X_min
    unscaled_value = scaled_value * (data_max - data_min) + data_min
    
    return unscaled_value

def prepare_future_exogenous_data(start_date, steps, temp_forecast, humidity_forecast, holiday_forecast):
    """Prepare future exogenous features"""
    future_dates = pd.date_range(start=start_date, periods=steps, freq='h')
    future_df = pd.DataFrame(index=future_dates)
    
    future_df['hour_raw'] = future_df.index.hour
    future_df['month_raw'] = future_df.index.month
    
    future_df['hour_sin'] = np.sin(2 * np.pi * future_df['hour_raw'] / 24)
    future_df['hour_cos'] = np.cos(2 * np.pi * future_df['hour_raw'] / 24)
    future_df['month_sin'] = np.sin(2 * np.pi * (future_df['month_raw'] - 1) / 12)
    future_df['month_cos'] = np.cos(2 * np.pi * (future_df['month_raw'] - 1) / 12)
    future_df['day_of_week'] = future_df.index.dayofweek
    future_df['holiday'] = holiday_forecast
    
    heat_index_sq_values = [
        calculate_heat_index_sq(temp, hum)
        for temp, hum in zip(temp_forecast, humidity_forecast)
    ]
    future_df['heat_index_sq'] = heat_index_sq_values
    
    return future_df[KNOWN_EXOGENOUS_FEATURES + EXTERNAL_EXOGENOUS_FEATURES]

def calculate_lagged_features(data_series, current_prediction=None):
    """Calculate lagged demand features - FIXED VERSION"""
    features = {}
    
    lag_mapping = {
        1: 'short_lag1', 2: 'short_lag2', 3: 'short_lag3',
        4: 'short_lag4', 5: 'short_lag5',
        23: 'daily_lag23', 24: 'daily_lag24', 25: 'daily_lag25',
        167: 'weekly_lag167', 168: 'weekly_lag168', 169: 'weekly_lag169'
    }
    
    # Use only historical data for lag calculations
    for lag, name in lag_mapping.items():
        if lag <= len(data_series):
            features[name] = data_series.iloc[-lag]
        else:
            # If not enough history, use the most recent available value
            features[name] = data_series.iloc[-1]
    
    # Calculate rolling means using only historical data
    if len(data_series) >= 3:
        features['roll_mean_3'] = data_series.iloc[-3:].mean()
    else:
        features['roll_mean_3'] = data_series.iloc[-1]
        
    if len(data_series) >= 6:
        features['roll_mean_6'] = data_series.iloc[-6:].mean()
    else:
        features['roll_mean_6'] = data_series.iloc[-1]
    
    return features

# --- Extended Weather Generation for Long-Range Forecasts ---

def generate_extended_synthetic_weather(start_date, end_date, df_historical=None):
    """
    Generate synthetic weather data for extended forecast periods.
    Uses seasonal patterns with realistic variability.
    """
    date_range = pd.date_range(
        start=datetime.combine(start_date, datetime.min.time()),
        end=datetime.combine(end_date, datetime.max.time()),
        freq='h'
    )
    
    # Enhanced seasonal patterns for Bangladesh climate
    seasonal_base_temp = {
        1: 20, 2: 24, 3: 28, 4: 30, 5: 31, 6: 30,
        7: 30, 8: 30, 9: 29, 10: 28, 11: 23, 12: 21
    }
    
    seasonal_base_humidity = {
        1: 70, 2: 65, 3: 60, 4: 65, 5: 75, 6: 85,
        7: 85, 8: 85, 9: 80, 10: 80, 11: 75, 12: 75
    }
    
    # Seasonal temperature amplitude (difference between day and night)
    seasonal_amplitude = {
        1: 6.5, 2: 6.5, 3: 5.5, 4: 5.0, 5: 4.5, 6: 4.0,
        7: 4.0, 8: 4.0, 9: 4.5, 10: 5.0, 11: 6.0, 12: 6.5
    }
    
    temps = []
    humidities = []
    
    for dt in date_range:
        hour = dt.hour
        month = dt.month
        day_of_year = dt.timetuple().tm_yday
        
        base_temp = seasonal_base_temp.get(month, 25)
        base_hum = seasonal_base_humidity.get(month, 70)
        amp_temp = seasonal_amplitude.get(month, 5.0)
        
        # Add seasonal progression with smooth transitions
        seasonal_progress = np.sin(2 * np.pi * (day_of_year - 80) / 365)  # Start spring around March 21
        base_temp += seasonal_progress * 2  # ±2°C seasonal variation
        
        # Daily temperature cycle
        hour_variation = -np.cos(2 * np.pi * (hour - 14) / 24)
        temp = base_temp + (hour_variation * amp_temp) + np.random.normal(0, 0.8)
        
        # Humidity cycle (inverse of temp)
        amp_hum = 25 if month in [11, 12, 1, 2] else 15
        humidity = base_hum - (hour_variation * amp_hum) + np.random.normal(0, 3)
        humidity = np.clip(humidity, 30, 98)
        
        # Add some weekly weather pattern variability
        if day_of_year % 7 == 0:  # Every week, simulate a weather system
            temp += np.random.normal(0, 2)
            humidity += np.random.normal(0, 5)
        
        temps.append(temp)
        humidities.append(humidity)
    
    df_weather = pd.DataFrame({
        'Datetime': date_range,
        'Temperature': temps,
        'Humidity': humidities
    })
    
    return df_weather

def get_api_date_limits():
    """Get the valid date range for Open-Meteo API"""
    today = datetime.now().date()
    # Open-Meteo forecast API provides data for up to 16 days in the future
    max_forecast_date = today + timedelta(days=16)
    # Minimum is tomorrow (or today for some regions)
    min_forecast_date = today
    return min_forecast_date, max_forecast_date

def fill_gap_with_synthetic_demand(df_historical, gap_start, gap_end, model=None, scaler=None):
    """
    Advanced Gap Filling: Uses "Same-Week-Last-Year" logic (52 weeks ago).
    """
    gap_hours = int((gap_end - gap_start).total_seconds() / 3600) + 1
    
    if gap_hours <= 0:
        return df_historical
        
    print(f"Filling {gap_hours} hours using 52-Week Lookback Strategy...")
    
    # 1. Calculate YoY Growth Factor
    last_date = df_historical.index[-1]
    start_comp = last_date - timedelta(days=30)
    
    try:
        recent_current = df_historical.loc[start_comp:last_date]
        start_hist = start_comp - timedelta(days=364)
        end_hist = last_date - timedelta(days=364)
        
        recent_hist = df_historical.loc[start_hist:end_hist]
        
        if len(recent_hist) == 0: 
            raise ValueError("No history")
        
        growth_factor = recent_current[TARGET_COLUMN].mean() / recent_hist[TARGET_COLUMN].mean()
        growth_factor = np.clip(growth_factor, 0.85, 1.15)
        
    except:
        growth_factor = 1.0

    # 2. Generate Gap Data
    new_rows = []
    current_time = gap_start
    
    for i in range(gap_hours):
        target_hist_time = current_time - timedelta(days=364)
        
        try:
            if target_hist_time in df_historical.index:
                hist_row = df_historical.loc[target_hist_time].copy()
            else:
                nearest = df_historical.index.get_indexer(
                    [target_hist_time], method='nearest'
                )[0]
                hist_row = df_historical.iloc[nearest].copy()
        except Exception:
            hist_row = df_historical.iloc[-1].copy()

        # Update Target (Demand)
        hist_row[TARGET_COLUMN] = hist_row[TARGET_COLUMN] * growth_factor
        
        # Update Time Features
        hist_row.name = current_time
        hist_row['hour_sin'] = np.sin(2 * np.pi * current_time.hour / 24)
        hist_row['hour_cos'] = np.cos(2 * np.pi * current_time.hour / 24)
        hist_row['month_sin'] = np.sin(2 * np.pi * (current_time.month - 1) / 12)
        hist_row['month_cos'] = np.cos(2 * np.pi * (current_time.month - 1) / 12)
        hist_row['day_of_week'] = current_time.dayofweek
        
        new_rows.append(hist_row)
        current_time += timedelta(hours=1)

    # 3. Combine and Return
    gap_df = pd.DataFrame(new_rows)
    gap_df.index.name = 'datetime'
    
    extended_data = pd.concat([df_historical, gap_df])
    
    return extended_data

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_weather_data_improved(start_date_str: str, end_date_str: str) -> Optional[pd.DataFrame]:
    """
    Fetches hourly weather forecast from Open-Meteo using standard requests library.
    """
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        
        params = {
            "latitude": DHAKA_LATITUDE,
            "longitude": DHAKA_LONGITUDE,
            "hourly": "temperature_2m,relative_humidity_2m",
            "timezone": "Asia/Dhaka",
            "start_date": start_date_str,
            "end_date": end_date_str
        }
        
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code == 400:
            try:
                error_data = response.json()
                if 'reason' in error_data:
                    st.error(f"API Error: {error_data['reason']}")
                else:
                    st.error("Bad Request: The selected date range may be invalid or too far in the future.")
                st.info("Open-Meteo provides forecasts for up to 16 days from today. Please select a valid date range.")
            except:
                st.error("Bad Request: Please check your date selection.")
            return None
        
        response.raise_for_status()
        
        data = response.json()
        
        if 'hourly' not in data:
            st.error("Invalid response from weather API")
            return None
        
        hourly = data['hourly']
        
        df_weather = pd.DataFrame({
            'Datetime': pd.to_datetime(hourly['time']),
            'Temperature': hourly['temperature_2m'],
            'Humidity': hourly['relative_humidity_2m']
        })
        
        # Remove timezone info for easier processing
        df_weather['Datetime'] = df_weather['Datetime'].dt.tz_localize(None)
        
        return df_weather
        
    except requests.exceptions.Timeout:
        st.error("⏱️ Request timed out. Please try again.")
        return None
    except requests.exceptions.RequestException as e:
        if "400" not in str(e):
            st.error(f"Network error: {e}")
        return None
    except Exception as e:
        st.error(f"Failed to fetch weather data: {e}")
        return None

# --- Forecasting Logic - FIXED VERSION ---

def multi_step_forecast_app(_model, _scaler, _df_hist_raw, steps, df_hourly_weather, daily_holiday_input, forecast_start_time=None):
    """
    FIXED Forecasting function - prevents upward drift by using only historical data for lag calculations.
    """
    
    SEQUENCE_LENGTH = getattr(_model, 'seq_len', 24 * 7)
    
    if forecast_start_time is None:
        start_time = _df_hist_raw.index[-1] + timedelta(hours=1)
    else:
        start_time = forecast_start_time
    
    # Prepare Exogenous Data
    temp_forecast = df_hourly_weather['Temperature'].values
    hum_forecast = df_hourly_weather['Humidity'].values
    
    hourly_holidays = []
    for i in range(steps):
        current_dt = start_time + timedelta(hours=i)
        current_date_key = current_dt.date()
        if current_date_key in daily_holiday_input.index:
            holiday_value = daily_holiday_input[current_date_key].item()
        else:
            holiday_value = 0
        hourly_holidays.append(holiday_value)
        
    holiday_forecast = np.array(hourly_holidays)
    
    future_exog_df = prepare_future_exogenous_data(
        start_time, steps, temp_forecast, hum_forecast, holiday_forecast
    )
    
    # Prepare History - CRITICAL FIX: Keep historical data separate
    required_history = max(169, SEQUENCE_LENGTH)
    historical_data = _df_hist_raw[ALL_FEATURES].iloc[-required_history:].copy()
    historical_demand = historical_data[TARGET_COLUMN].copy()
    
    # Create a working copy that we'll use for sequence building
    working_data = historical_data.copy()
    
    predictions = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(steps):
        current_time = future_exog_df.index[i]
        
        # 1. Get Exogenous & Lagged Features - USE ONLY HISTORICAL DATA
        current_exog = future_exog_df.loc[current_time]
        
        # CRITICAL FIX: Calculate lags using ONLY historical data, not predictions
        current_lags = calculate_lagged_features(historical_demand)
        
        current_features = current_exog.to_dict()
        current_features.update(current_lags)
        
        current_df = pd.DataFrame([current_features], index=[current_time])
        
        # Use the last known historical value for target in the input sequence
        last_known_value = historical_demand.iloc[-1]
        current_df[TARGET_COLUMN] = float(last_known_value)
        
        # Ensure correct column order
        current_df = current_df[ALL_FEATURES]
        
        # 2. Create Sequence using working data (which includes previous predictions)
        sequence_input = pd.concat([
            working_data[ALL_FEATURES].iloc[-(SEQUENCE_LENGTH - 1):],
            current_df
        ])
        
        # 3. Scale
        sequence_scaled = _scaler.transform(sequence_input.values)
        input_tensor = torch.tensor(sequence_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        # 4. Predict
        with torch.no_grad():
            prediction_scaled = _model(input_tensor).cpu()
            prediction_scaled_val = prediction_scaled.detach().numpy()[0, 0]
        
        # 5. Inverse Scale Prediction
        prediction = inverse_scale_demand(prediction_scaled_val, _scaler)
        predictions.append(prediction)
        
        # 6. Update working data with prediction for next sequence
        current_df.loc[current_time, TARGET_COLUMN] = prediction
        working_data = pd.concat([working_data.iloc[1:], current_df])
        
        # Progress Update
        if i % 24 == 0 or i == steps - 1:
            progress = (i + 1) / steps
            progress_bar.progress(progress)
            status_text.text(f"Forecasting: {i+1}/{steps} hours completed ({progress*100:.1f}%)")
    
    progress_bar.empty()
    status_text.empty()
    
    forecast_results = pd.DataFrame({
        'Predicted Demand': predictions,
    }, index=future_exog_df.index)
    
    return forecast_results

# --- Enhanced UI Components ---

def display_model_comparison():
    """Display comparison table of all models"""
    st.markdown("### Model Comparison")
    
    comparison_data = []
    for model_name, config in MODEL_CONFIGS.items():
        comparison_data.append({
            "Model": model_name,
            "Architecture": config['arch_name'],
            "MAPE": config['static_metrics']['MAPE'],
            "R² Score": config['static_metrics']['R2'],
            "Description": config['description']
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True, hide_index=True)

def display_static_evaluation(model_type_key):
    """Enhanced display of static performance metrics"""
    config = MODEL_CONFIGS[model_type_key]
    
    st.markdown("### Model Performance Evaluation")

    st.caption(
        "Metrics and plots below are from the original training run on real "
        "load data. The interactive forecast uses the demo series, so its "
        "accuracy won't match these figures."
    )

    # Info card
    st.markdown(f'<div class="model-info-box"> {config["arch_name"]} - {config["description"]}</div>', unsafe_allow_html=True)
    
    # Metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Test MAPE", config['static_metrics']['MAPE'], 
                 delta=None, delta_color="inverse")
    with col2:
        st.metric("R² Score", config['static_metrics']['R2'])
    with col3:
        st.metric("Hidden Units", config['static_metrics']['Units'])
    with col4:
        st.metric("LSTM Layers", config['static_metrics']['Layers'])
    with col5:
        st.metric("CNN Config", config['static_metrics']['CNN Config'])
    
    st.markdown("---")
    
    # Display plots
    st.markdown("### Visualization")
    
    if not os.path.exists(config['eval_img']) or not os.path.exists(config['train_img']):
        st.warning(f"Plot images not found for **{model_type_key}**")
        return
    
    try:
        tab1, tab2 = st.tabs(["Test Set Predictions", "Training History"])
        
        with tab1:
            st.image(config['eval_img'], use_container_width=True,
                    caption="Actual vs Predicted Demand on Test Set")
        
        with tab2:
            st.image(config['train_img'], use_container_width=True,
                    caption="Training Loss and Learning Rate History")

            # Training procedure summary table
            st.markdown("---")
            
            # Define the Data
            cnn_lstm_info = [
                # Section 1: Feature Engineering
                {"Category": "Feature Engineering", "Component": "Target Variable", "Description": "<b>demand</b> (Electricity load)"},
                {"Category": "Feature Engineering", "Component": "Cyclical Time", "Description": "<code>hour_sin</code>, <code>hour_cos</code>, <code>month_sin</code>, <code>month_cos</code>, <code>day_of_week</code>"},
                {"Category": "Feature Engineering", "Component": "Weather", "Description": "<code>heat_index_sq</code> (Squared Heat Index, derived from Temp & Humidity)"},
                {"Category": "Feature Engineering", "Component": "Events", "Description": "<code>holiday</code> (Binary flag)"},
                {"Category": "Feature Engineering", "Component": "Lag Features", "Description": "• <b>Short:</b> Lags 1–5 (hours)<br>• <b>Daily:</b> Lags 23–25 (yesterday)<br>• <b>Weekly:</b> Lags 167–169 (last week)"},
                {"Category": "Feature Engineering", "Component": "Rolling Stats", "Description": "<code>roll_mean_3</code> (3hr avg), <code>roll_mean_6</code> (6hr avg)"},
                
                # Section 2: Preprocessing
                {"Category": "Preprocessing", "Component": "Scaling", "Description": "MinMaxScaler (Range [0, 1]) applied to all features"},
                {"Category": "Preprocessing", "Component": "Cleaning", "Description": "Interpolation (Linear) → Backfill → Forwardfill<br>Outlier Capping (IQR × 3)"},
                {"Category": "Preprocessing", "Component": "Data Structure", "Description": "<b>Sequence Length:</b> 168 hours (7 days)<br><b>Split:</b> 90% Train / 10% Test"},
        
                # Section 3: Model Architecture
                {"Category": "Model Architecture", "Component": "Type", "Description": "Hybrid <b>1D CNN + LSTM</b>"},
                {"Category": "Model Architecture", "Component": "CNN Layer", "Description": "Filters: 64, Kernel: 3, Pool Size: 2"},
                {"Category": "Model Architecture", "Component": "LSTM Layer", "Description": "Hidden Size: 64, Layers: 2, Dropout: 0.2"},
                {"Category": "Model Architecture", "Component": "Head", "Description": "Fully Connected (Linear) → Output (Scalar)"},
        
                # Section 4: Training Config
                {"Category": "Training Config", "Component": "Loss Function", "Description": "Combined: 0.7 × MSE + 0.3 × MAE"},
                {"Category": "Training Config", "Component": "Optimizer", "Description": "AdamW (LR: 0.001, Weight Decay: 1e-4)"},
                {"Category": "Training Config", "Component": "Scheduler", "Description": "ReduceLROnPlateau (Factor: 0.5, Patience: 5)"},
                {"Category": "Training Config", "Component": "Constraints", "Description": "<b>Batch Size:</b> 32<br><b>Grad Clipping:</b> 0.5<br><b>Early Stopping:</b> Patience of 10 epochs"},
            ]

            att_info = [
                # Section 1: Feature Engineering
                {"Category": "Feature Engineering", "Component": "Target Variable", "Description": "<b>demand</b> (Electricity load)"},
                {"Category": "Feature Engineering", "Component": "Cyclical Time", "Description": "<code>hour_sin</code>, <code>hour_cos</code>, <code>month_sin</code>, <code>month_cos</code>, <code>day_of_week</code>"},
                {"Category": "Feature Engineering", "Component": "Weather", "Description": "<code>heat_index_sq</code> (Squared Heat Index)"},
                {"Category": "Feature Engineering", "Component": "Events", "Description": "<code>holiday</code> (Binary flag)"},
                {"Category": "Feature Engineering", "Component": "Lag Features", "Description": "• <b>Short:</b> Lags 1–5 (hours)<br>• <b>Daily:</b> Lags 23–25 (yesterday)<br>• <b>Weekly:</b> Lags 167–169 (last week)"},
                {"Category": "Feature Engineering", "Component": "Rolling Stats", "Description": "<code>roll_mean_3</code>, <code>roll_mean_6</code>"},
                
                # Section 2: Preprocessing
                {"Category": "Preprocessing", "Component": "Scaling", "Description": "MinMaxScaler (Range [0, 1])"},
                {"Category": "Preprocessing", "Component": "Cleaning", "Description": "Interpolation → Outlier Capping (IQR × 3)"},
                {"Category": "Preprocessing", "Component": "Data Structure", "Description": "<b>Sequence Length:</b> 168 hours (7 days)<br><b>Split:</b> 90% Train / 10% Test"},
        
                # Section 3: Model Architecture
                {"Category": "Model Architecture", "Component": "Type", "Description": "<b>Enhanced BiLSTM + Attention</b>"},
                {"Category": "Model Architecture", "Component": "Input Block", "Description": "Linear → ReLU → BatchNorm1d"},
                {"Category": "Model Architecture", "Component": "Recurrent Layers", "Description": "<b>Bidirectional LSTM</b> (3 Layers, Hidden Size: 64)"},
                {"Category": "Model Architecture", "Component": "Attention", "Description": "Context vector via Softmax weights"},
                {"Category": "Model Architecture", "Component": "Head", "Description": "Dense Layers with <b>Batch Normalization</b> & Dropout (0.3)"},
        
                # Section 4: Training Config
                {"Category": "Training Config", "Component": "Loss Function", "Description": "Combined: 0.7 × MSE + 0.3 × MAE"},
                {"Category": "Training Config", "Component": "Optimizer", "Description": "AdamW (LR: 0.0005, Weight Decay: 1e-4)"},
                {"Category": "Training Config", "Component": "Scheduler", "Description": "ReduceLROnPlateau (Factor: 0.5, Patience: 7)"},
                {"Category": "Training Config", "Component": "Constraints", "Description": "<b>Batch Size:</b> 32<br><b>Grad Clipping:</b> 0.5<br><b>Early Stopping:</b> Patience of 15 epochs"},
            ]

            bilstm_info = [
                # Section 1: Feature Engineering
                {"Category": "Feature Engineering", "Component": "Target Variable", "Description": "<b>demand</b> (Electricity load)"},
                {"Category": "Feature Engineering", "Component": "Cyclical Time", "Description": "<code>hour_sin</code>, <code>hour_cos</code>, <code>month_sin</code>, <code>month_cos</code>, <code>day_of_week</code>"},
                {"Category": "Feature Engineering", "Component": "Weather", "Description": "<code>heat_index</code> (Standard Heat Index)"},
                {"Category": "Feature Engineering", "Component": "Events", "Description": "<code>holiday</code> (Binary flag)"},
                {"Category": "Feature Engineering", "Component": "Lag Features", "Description": "• <b>Short:</b> Lags 1–5<br>• <b>Daily:</b> Lags 23–25<br>• <b>Weekly:</b> Lags 167–169"},
                {"Category": "Feature Engineering", "Component": "Rolling Stats", "Description": "<code>roll_mean_3</code>, <code>roll_mean_6</code>"},
                
                # Section 2: Preprocessing
                {"Category": "Preprocessing", "Component": "Scaling", "Description": "MinMaxScaler (Range [0, 1])"},
                {"Category": "Preprocessing", "Component": "Cleaning", "Description": "Interpolation (Linear) → Backfill → Forwardfill"},
                {"Category": "Preprocessing", "Component": "Data Structure", "Description": "<b>Sequence Length:</b> 168 hours (7 days)<br><b>Split:</b> 90% Train / 10% Test"},
        
                # Section 3: Model Architecture
                {"Category": "Model Architecture", "Component": "Type", "Description": "Standard <b>BiLSTM</b>"},
                {"Category": "Model Architecture", "Component": "Recurrent Layers", "Description": "<b>Bidirectional LSTM</b> (2 Layers, Hidden Size: 64)"},
                {"Category": "Model Architecture", "Component": "Head", "Description": "Fully Connected (Linear) → Output (Scalar)"},
                {"Category": "Model Architecture", "Component": "Dropout", "Description": "0.2 (between LSTM layers)"},
        
                # Section 4: Training Config
                {"Category": "Training Config", "Component": "Loss Function", "Description": "MSE Loss"},
                {"Category": "Training Config", "Component": "Optimizer", "Description": "Adam (LR: 0.001)"},
                {"Category": "Training Config", "Component": "Scheduler", "Description": "StepLR (Step Size: 10, Gamma: 0.1)"},
                {"Category": "Training Config", "Component": "Constraints", "Description": "<b>Batch Size:</b> 32<br><b>Epochs:</b> 50 (Fixed)"},
            ]
        
            # Styling Logic
            def style_dataframe(df):
                # CSS styles for the table
                styles = [
                    # Header style
                    dict(selector="th", props=[
                        ("background-color", "#2b303b"),
                        ("color", "white"),
                        ("font-family", "sans-serif"),
                        ("font-size", "15px"),
                        ("text-align", "left"),
                        ("padding", "10px")
                    ]),
                    # Cell style
                    dict(selector="td", props=[
                        ("font-family", "sans-serif"),
                        ("font-size", "14px"),
                        ("padding", "10px"),
                        ("border-bottom", "1px solid #e0e0e0"),
                        ("vertical-align", "top")
                    ]),
                    # Row hover effect
                    dict(selector="tr:hover", props=[("background-color", "#f5f5f5")])
                ]
                
                # Apply styles to DataFrame
                styler = df.style.set_table_styles(styles).hide(axis="index")
                
                # Distinct styling for the Category column
                styler.map(lambda x: 'font-weight: bold; color: #2c3e50; background-color: #f8f9fa;', subset=['Category'])
                
                # Bold styling for the Component column
                styler.map(lambda x: 'font-weight: 600;', subset=['Component'])
                
                return styler.to_html(escape=False)
                
            if config["arch_name"] == "1D CNN + LSTM":
                cnn_info_df = pd.DataFrame(cnn_lstm_info)
                st.markdown(style_dataframe(cnn_info_df), unsafe_allow_html=True)
            elif config["arch_name"] == "BiLSTM + Attention + Residual":
                att_df_info = pd.DataFrame(att_info)
                st.markdown(style_dataframe(att_df_info), unsafe_allow_html=True)
            else:
                bilstm_df_info = pd.DataFrame(bilstm_info)
                st.markdown(style_dataframe(bilstm_df_info), unsafe_allow_html=True)
    
    except Exception as e:
        st.error(f"Error displaying images: {e}")

def display_forecast_form(model, scaler, df_raw):
    """Enhanced interactive forecast form with extended date range"""
    st.markdown("### Future Demand Forecast")
    st.markdown("Generate hourly load forecasts against live or synthetic weather data")
    
    last_date = df_raw.index[-1].date()
    last_datetime = df_raw.index[-1]
    
    # Get valid API date range
    min_api_date, max_api_date = get_api_date_limits()
    
    # Sidebar configuration
    st.sidebar.markdown("### Forecast Configuration")
    
    # Show data availability info
    st.sidebar.success(f"""
    **Historical Data:**
    - Last available: `{last_date}`
    - Records: `{len(df_raw):,}` hours
    """)
    
    # Show API date limits
    st.sidebar.info(f"""
    **Weather Sources:**
    - Real data: Up to 16 days via Open-Meteo API
    - Synthetic data: Beyond 16 days (unlimited)
    """)
    
    # Extended date selection
    default_start_date = last_date + timedelta(days=1)
    
    col_start, col_end = st.sidebar.columns(2)
    with col_start:
        start_date = st.date_input(
            "Start Date", 
            default_start_date,
            min_value=default_start_date,
            help="First day of forecast period (any future date)"
        )
    with col_end:
        default_end = start_date + timedelta(days=6)
        
        end_date = st.date_input(
            "End Date", 
            default_end,
            min_value=start_date,
            help="Last day of forecast period (any future date)"
        )
        
    # Calculate forecast duration
    forecast_days = (end_date - start_date).days + 1
    total_hours = forecast_days * 24
    
    # Warn for very long forecasts
    if forecast_days > 30:
        st.sidebar.warning(f"Long forecast: {forecast_days} days")
        st.sidebar.info(f"Total hours to forecast: {total_hours:,}")
    elif forecast_days > 7:
        st.sidebar.info(f"Forecast duration: {forecast_days} days")
    
    # Calculate gap information
    gap_start = last_datetime + timedelta(hours=1)
    forecast_start = datetime.combine(start_date, datetime.min.time())
    
    # Check if weather data starts at a different hour
    if 'df_weather' in st.session_state and st.session_state['df_weather'] is not None:
        potential_weather_start = st.session_state['df_weather']['Datetime'].iloc[0]
        if potential_weather_start.date() == start_date:
            forecast_start = potential_weather_start
    
    has_gap = forecast_start > gap_start
    
    if has_gap:
        gap_hours = int((forecast_start - gap_start).total_seconds() / 3600)
        gap_days = gap_hours / 24
    else:
        gap_hours = 0
        gap_days = 0
    
    if has_gap:
        st.sidebar.warning(f"""
         **Gap Detected:**
        - Historical ends: `{last_date}`
        - Forecast starts: `{forecast_start.strftime('%Y-%m-%d %H:%M')}`
        - Gap: `{gap_days:.1f}` days (`{gap_hours}` hours)
        
        Gap will be filled with synthetic data.
        """)
    
    st.sidebar.markdown("---")
    
    start_date_str = start_date.strftime("%Y-%m-%d")
    end_date_str = end_date.strftime("%Y-%m-%d")
    
    # Step 1: Weather Data
    st.markdown("#### Step 1️⃣: Fetch Weather Data")
    st.markdown(f"Location: **Dhaka** (Lat: {DHAKA_LATITUDE}, Lon: {DHAKA_LONGITUDE})")
    
    # Check if dates are within API range
    dates_in_api_range = (start_date >= min_api_date and end_date <= max_api_date)
    
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        if has_gap:
            st.warning(f"Gap of {gap_days:.1f} days will be filled with synthetic data first")
        st.info(f"Forecast period: **{start_date_str}** to **{end_date_str}** ({forecast_days} days, {total_hours} hours)")
    
    with col2:
        if dates_in_api_range:
            if st.button("Fetch Real Weather", type="primary", use_container_width=True):
                with st.spinner("Fetching weather data from API..."):
                    fetch_weather_data_improved.clear()
                    st.session_state['df_weather'] = fetch_weather_data_improved(start_date_str, end_date_str)
                    st.session_state['weather_source'] = 'API'
                    if st.session_state['df_weather'] is not None:
                        st.success("Real weather data loaded!")
                        st.rerun()
        else:
            st.button("Fetch Real Weather", disabled=True, use_container_width=True,
                      help="Dates outside API range - use synthetic weather")
    
    with col3:
        if st.button("Use Synthetic Weather", use_container_width=True,
                    help="Generate weather based on seasonal patterns"):
            with st.spinner(f"Generating {forecast_days} days of synthetic weather data..."):
                st.session_state['df_weather'] = generate_extended_synthetic_weather(start_date, end_date)
                st.session_state['weather_source'] = 'Synthetic'
                st.success(f"{forecast_days} days of synthetic weather data generated!")
                st.rerun()
    
    if dates_in_api_range:
        st.success("Using **real weather forecast** from Open-Meteo API")
    else:
        st.info("ℹ️ Using **synthetic weather data** based on Dhaka's seasonal patterns")
    
    if 'df_weather' not in st.session_state or st.session_state['df_weather'] is None:
        st.info("Click'Fetch Real Weather'(if dates are valid) or'Use Synthetic Weather'to continue")
        st.stop()
    
    # Show weather source
    weather_source = st.session_state.get('weather_source', 'Unknown')
    if weather_source == 'API':
        st.success("Using **real weather forecast** from Open-Meteo API")
    elif weather_source == 'Synthetic':
        st.info("ℹ️ Using **synthetic weather data** based on Dhaka's seasonal patterns")
    
    df_weather = st.session_state['df_weather'].copy()
    
    # Filter to selected range
    start_dt = datetime.combine(start_date, datetime.min.time())
    end_dt = datetime.combine(end_date, datetime.max.time()).replace(minute=0, second=0, microsecond=0)
    
    df_hourly_forecast = df_weather[
        (df_weather['Datetime'] >= start_dt) & 
        (df_weather['Datetime'] <= end_dt)
    ].reset_index(drop=True)
    
    if df_hourly_forecast.empty:
        st.error("No hourly data available for selected range. Please try different dates.")
        st.stop()
    
    total_steps = len(df_hourly_forecast)
    
    # Verify that weather data aligns with our forecast window
    expected_start = datetime.combine(start_date, datetime.min.time())
    actual_start = df_hourly_forecast['Datetime'].iloc[0]
    
    if actual_start != expected_start:
        st.warning(f"Weather data starts at {actual_start}, adjusting forecast start time.")
        forecast_start = actual_start
    
    # Weather data preview
    with st.expander("Weather Forecast Preview", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Temperature Statistics (°C)**")
            temp_stats = df_hourly_forecast['Temperature'].describe()
            st.dataframe(temp_stats.to_frame().T, use_container_width=True)
        
        with col2:
            st.markdown("**Humidity Statistics (%)**")
            hum_stats = df_hourly_forecast['Humidity'].describe()
            st.dataframe(hum_stats.to_frame().T, use_container_width=True)
        
        # Quick visualization
        if forecast_days <= 30:  # Only show detailed plot for shorter periods
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            ax1.plot(df_hourly_forecast['Datetime'], df_hourly_forecast['Temperature'], 
                    color='orangered', linewidth=1)
            ax1.set_title('Temperature Forecast')
            ax1.set_xlabel('Date/Time')
            ax1.set_ylabel('Temperature (°C)')
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
            
            ax2.plot(df_hourly_forecast['Datetime'], df_hourly_forecast['Humidity'], 
                    color='steelblue', linewidth=1)
            ax2.set_title('Humidity Forecast')
            ax2.set_xlabel('Date/Time')
            ax2.set_ylabel('Humidity (%)')
            ax2.grid(True, alpha=0.3)
            ax2.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Weather visualization available for forecasts ≤ 30 days")
    
    st.success(f"Loaded **{total_steps} hours** of weather data ({forecast_days} days)")
    
    # Step 2: Holiday Configuration
    st.markdown("---")
    st.markdown("#### Step 2️⃣: Configure Holiday Schedule")
    
    daily_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    if 'df_holiday_input' not in st.session_state:
        st.session_state['df_holiday_input'] = pd.DataFrame({
            'Date': daily_dates,
            'Holiday': [False] * forecast_days
        })
    else:
        current_dates = st.session_state['df_holiday_input']['Date'].dt.date.tolist()
        if current_dates != daily_dates.date.tolist():
            st.session_state['df_holiday_input'] = pd.DataFrame({
                'Date': daily_dates,
                'Holiday': [False] * forecast_days
            })
    
    st.markdown("Mark holidays in the forecast period:")
    
    # For long forecasts, show a more compact holiday editor
    if forecast_days > 30:
        st.info(f"{forecast_days} days in forecast period. Use the table below to mark holidays.")
    
    edited_holiday_df = st.data_editor(
        st.session_state['df_holiday_input'],
        column_config={
            "Date": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD", disabled=True),
            "Holiday": st.column_config.CheckboxColumn("Is Holiday?", help="Check if this day is a holiday")
        },
        hide_index=True,
        num_rows="fixed",
        key="holiday_editor",
        use_container_width=True
    )
    
    holiday_count = edited_holiday_df['Holiday'].sum()
    if holiday_count > 0:
        st.info(f"{holiday_count} holiday(s) marked in forecast period")
    
    # Step 3: Generate Forecast
    st.markdown("---")
    st.markdown("#### Step 3️⃣: Generate Load Forecast")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.markdown(f"**Ready to forecast {total_steps} hours** ({forecast_days} days) using {model.__class__.__name__}")
        if forecast_days > 30:
            st.warning("⏳ Long forecast ahead - this may take several minutes")
    
    with col2:
        generate_btn = st.button("Generate Forecast", type="primary", use_container_width=True)
    
    with col3:
        if st.button("Reset", use_container_width=True):
            if 'df_weather' in st.session_state:
                del st.session_state['df_weather']
            if 'df_holiday_input' in st.session_state:
                del st.session_state['df_holiday_input']
            st.rerun()
    
    if generate_btn:
        daily_holiday_series = edited_holiday_df.set_index(
            edited_holiday_df['Date'].dt.date
        )['Holiday'].astype(int)
        
        try:
            # Step 1: Fill gap if exists
            df_for_forecast = df_raw.copy()
            
            if has_gap:
                st.markdown("---")
                st.markdown("### Gap Filling Process")
                st.info(f"Filling {gap_hours}-hour gap ({gap_days:.1f} days) between historical data and forecast period...")
                
                gap_end = forecast_start - timedelta(hours=1)
                
                with st.spinner("Filling gap with synthetic demand predictions..."):
                    df_for_forecast = fill_gap_with_synthetic_demand(
                        df_raw, gap_start, gap_end, model, scaler
                    )
                
                # Show gap filling summary
                gap_data = df_for_forecast.loc[gap_start:gap_end, TARGET_COLUMN]
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Gap Hours Filled", len(gap_data))
                with col2:
                    st.metric("Avg Gap Demand", f"{gap_data.mean():.2f}")
                with col3:
                    st.metric("Gap Data Range", f"{gap_data.min():.0f} - {gap_data.max():.0f}")
            
            # Step 2: Generate actual forecast
            st.markdown("---")
            st.info(f"Generating forecast from **{forecast_start.strftime('%Y-%m-%d %H:%M')}** for **{total_steps}** hours ({forecast_days} days)")
            
            with st.spinner(f"Generating {forecast_days}-day forecast... This may take a while for long periods."):
                forecast_results = multi_step_forecast_app(
                    model, scaler, df_for_forecast, total_steps, 
                    df_hourly_forecast, daily_holiday_series,
                    forecast_start_time=forecast_start
                )
            
            st.success(f"{forecast_days}-day forecast generated successfully!")
            
            # Display results
            st.markdown("---")
            st.markdown("### Forecast Results")
            
            # Add metadata
            if has_gap:
                st.info(f"ℹ️ This forecast used **{gap_hours} hours** ({gap_days:.1f} days) of synthetic gap-filled data to bridge from historical data ({last_date}) to forecast period ({forecast_start.strftime('%Y-%m-%d %H:%M')}).")
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Max Demand", f"{forecast_results['Predicted Demand'].max():.2f}")
            with col2:
                st.metric("Min Demand", f"{forecast_results['Predicted Demand'].min():.2f}")
            with col3:
                st.metric("Avg Demand", f"{forecast_results['Predicted Demand'].mean():.2f}")
            with col4:
                st.metric("Std Dev", f"{forecast_results['Predicted Demand'].std():.2f}")
            
            # Main forecast plot
            st.markdown("#### Demand Forecast Visualization")
            
            fig, ax = plt.subplots(figsize=(14, 6))
            
            # Plot historical data (last 7 days for context)
            hist_window = min(168, len(df_raw))  # Last 7 days or available data
            hist_data = df_raw[TARGET_COLUMN].iloc[-hist_window:]
            ax.plot(hist_data.index, hist_data.values, 
                    label='Historical Data', color='blue', linewidth=1.5, alpha=0.7)
            
            # Plot gap data if exists
            if has_gap and 'df_for_forecast' in locals():
                gap_data_plot = df_for_forecast.loc[gap_start:gap_end, TARGET_COLUMN]
                if len(gap_data_plot) > 0:
                    ax.plot(gap_data_plot.index, gap_data_plot.values, 
                            label='Gap-Filled (Synthetic)', color='orange', linewidth=1.5, 
                            linestyle='--', alpha=0.7)
            
            # Plot forecast - for long forecasts, use a simpler line
            line_style = '-' if forecast_days <= 30 else '-'
            line_alpha = 0.8 if forecast_days <= 30 else 0.7
            line_width = 2 if forecast_days <= 30 else 1
            
            ax.plot(forecast_results.index, forecast_results['Predicted Demand'], 
                    label='Predicted Demand', color='darkgreen', 
                    linewidth=line_width, alpha=line_alpha)
            
            if forecast_days <= 30:
                ax.fill_between(forecast_results.index, forecast_results['Predicted Demand'], 
                                alpha=0.2, color='green')
            
            # Mark holidays on the plot
            for idx, row in edited_holiday_df.iterrows():
                if row['Holiday']:
                    holiday_date = row['Date']
                    ax.axvspan(holiday_date, holiday_date + timedelta(days=1), 
                             alpha=0.1, color='red', label='Holiday' if idx == 0 else '')
            
            # Add vertical line to separate sections
            if has_gap:
                ax.axvline(x=gap_start, color='gray', linestyle=':', linewidth=2, alpha=0.5, label='Gap Start')
                ax.axvline(x=forecast_start, color='purple', linestyle=':', linewidth=2, alpha=0.5, label='Forecast Start')
            else:
                ax.axvline(x=forecast_start, color='purple', linestyle=':', linewidth=2, alpha=0.5, label='Forecast Start')
            
            ax.set_title(f'Demand Forecast: {forecast_days} Days', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Date/Time', fontsize=12)
            ax.set_ylabel('Demand (MW)', fontsize=12)
            ax.grid(True, alpha=0.4)
            ax.tick_params(axis='x', rotation=45)
            ax.legend(loc='best', fontsize=10)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Daily aggregation
            st.markdown("#### Daily Summary")
            
            forecast_results_daily = forecast_results.copy()
            forecast_results_daily['Date'] = forecast_results_daily.index.date
            
            daily_summary = forecast_results_daily.groupby('Date').agg({
                'Predicted Demand': ['max', 'min', 'mean']
            }).round(2)
            
            daily_summary.columns = ['Peak Demand', 'Min Demand', 'Avg Demand']
            
            # Show only first and last 5 days for long forecasts
            if forecast_days > 10:
                st.info(f"Showing first and last 5 days of {forecast_days}-day forecast")
                first_days = daily_summary.head(5)
                last_days = daily_summary.tail(5)
                summary_display = pd.concat([first_days, last_days])
                st.dataframe(summary_display, use_container_width=True, hide_index=True)
            else:
                st.dataframe(daily_summary, use_container_width=True, hide_index=True)
            
            # Weekly aggregation for long forecasts
            if forecast_days > 14:
                st.markdown("#### Weekly Summary")
                
                forecast_results_weekly = forecast_results.copy()
                forecast_results_weekly['Week'] = forecast_results_weekly.index.isocalendar().week
                forecast_results_weekly['Year'] = forecast_results_weekly.index.year
                
                weekly_summary = forecast_results_weekly.groupby(['Year', 'Week']).agg({
                    'Predicted Demand': ['max', 'min', 'mean']
                }).round(2)
                
                weekly_summary.columns = ['Peak Demand', 'Min Demand', 'Avg Demand']
                                
                st.dataframe(weekly_summary, use_container_width=True, hide_index=True)
            
            # Hourly pattern analysis (for shorter forecasts)
            if forecast_days <= 30:
                with st.expander("Hourly Pattern Analysis", expanded=False):
                    forecast_results_copy = forecast_results.copy()
                    forecast_results_copy['Hour'] = forecast_results_copy.index.hour
                    
                    hourly_avg = forecast_results_copy.groupby('Hour')['Predicted Demand'].mean()
                    
                    fig, ax = plt.subplots(figsize=(12, 5))
                    ax.bar(hourly_avg.index, hourly_avg.values, color='steelblue', alpha=0.7)
                    ax.set_title('Average Demand by Hour of Day', fontsize=14, fontweight='bold')
                    ax.set_xlabel('Hour', fontsize=12)
                    ax.set_ylabel('Average Demand (MW)', fontsize=12)
                    ax.grid(True, alpha=0.3, axis='y')
                    ax.set_xticks(range(0, 24))
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
            
            # Raw data export
            st.markdown("---")
            st.markdown("#### Export Forecast Data")
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Show only a preview for very long forecasts
                if forecast_days > 30:
                    st.info(f"Showing preview of {len(forecast_results)} hourly records")
                    st.dataframe(forecast_results.head(100), use_container_width=True)
                else:
                    st.dataframe(forecast_results, use_container_width=True)
            
            with col2:
                csv = forecast_results.to_csv()
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"load_forecast_{start_date_str}_to_{end_date_str}_{forecast_days}days.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        except Exception as e:
            st.error(f"Forecast generation failed: {e}")
            with st.expander("Error Details"):
                st.exception(e)

# --- Main Application ---

def main():
    """Main Streamlit app function with enhanced UI"""
    
    st.set_page_config(
        page_title="Metro Grid STLF System",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'About': "Short-term load forecasting with CNN-LSTM and BiLSTM models. Runs on demo data."
        }
    )
    
    st.markdown("""
    <style>
      #MainMenu, footer {visibility: hidden;}
      .block-container {padding-top: 2.2rem; max-width: 1400px;}
      h1 {font-size: 1.85rem; font-weight: 650; letter-spacing: -0.01em;}

      div[data-testid="stMetric"] {
          background: rgba(255,255,255,0.04);
          border: 1px solid rgba(255,255,255,0.10);
          border-left: 3px solid #4c8bf5;
          border-radius: 6px;
          padding: 0.8rem 1rem;
      }
      div[data-testid="stMetricValue"] {font-size: 1.4rem;}
      div[data-testid="stMetricLabel"] {opacity: 0.75; font-size: 0.8rem;}

      .sidebar-brand {
          border: 1px solid rgba(255,255,255,0.12);
          border-left: 3px solid #4c8bf5;
          border-radius: 6px;
          padding: 0.9rem 0.7rem;
          text-align: center;
          font-weight: 600;
          letter-spacing: 0.04em;
          margin-bottom: 1rem;
      }
      .sidebar-brand small {opacity: 0.7; font-weight: 400; letter-spacing: 0;}

      .model-info-box {
          background: rgba(76,139,245,0.10);
          border-left: 3px solid #4c8bf5;
          border-radius: 6px;
          padding: 0.9rem 1.1rem;
          margin-bottom: 1.2rem;
          font-size: 0.95rem;
      }
      .demo-note {
          background: rgba(76,139,245,0.10);
          border-left: 3px solid #4c8bf5;
          border-radius: 4px;
          padding: 0.6rem 0.9rem;
          font-size: 0.85rem;
          opacity: 0.9;
          margin-bottom: 1.2rem;
      }
    </style>
""", unsafe_allow_html=True)

    st.title("Short-Term Load Forecasting")
    st.caption("Hourly electricity demand prediction with CNN-LSTM and BiLSTM models")

    st.markdown(
        '<div class="demo-note">Running on a generated load series. It behaves '
        'like a real metropolitan grid but describes no real system.</div>',
        unsafe_allow_html=True,
    )
    
    st.sidebar.markdown(
        '<div class="sidebar-brand">Load Forecasting'
        '<br><small>CNN-LSTM &middot; BiLSTM</small></div>',
        unsafe_allow_html=True,
    )

    st.sidebar.subheader("Model")
    model_type = st.sidebar.selectbox(
        "Forecasting model",
        list(MODEL_CONFIGS.keys()),
        label_visibility="collapsed",
    )
    st.sidebar.caption(MODEL_CONFIGS[model_type]['description'])

    st.sidebar.divider()
    st.sidebar.caption(
        f"Device: {DEVICE}  \n"
        f"Sequence length: {SEQUENCE_LENGTH} hours  \n"
        f"Features: {len(ALL_FEATURES)}  \n"
        f"Weather: Dhaka via Open-Meteo"
    )
    
    # Load data
    with st.spinner("Loading historical data..."):
        df_raw = load_historical_data()
    
    with st.spinner(f"Loading {model_type} model..."):
        model, scaler, config = load_model_artifacts(model_type)
    
    if df_raw is None or model is None or scaler is None:
        st.stop()
    
    st.sidebar.divider()
    st.sidebar.caption(f"History ends {df_raw.index[-1].strftime('%Y-%m-%d %H:%M')}")

    tab1, tab2, tab3 = st.tabs(["Model evaluation", "Generate forecast", "Model comparison"])
    
    with tab1:
        display_static_evaluation(model_type)
    
    with tab2:
        display_forecast_form(model, scaler, df_raw)
    
    with tab3:
        display_model_comparison()
        st.divider()
        st.subheader("Which model to use")
        st.markdown("""
        - **CNN-LSTM Hybrid** picks up local shape in the sequence before the
          recurrent layers see it, so it handles sharp intraday swings well.
        - **Enhanced BiLSTM + Attention** scored best overall. The attention
          layer lets it weight the parts of the week that actually matter.
        - **Pure BiLSTM** is the baseline. Simplest and quickest of the three.

        Forecast horizon is not capped. Real weather comes from Open-Meteo for
        the first 16 days; past that the app generates weather from seasonal
        normals. Any gap between the end of the history and the start of the
        forecast window is filled from the same week a year earlier, scaled by
        recent year-on-year growth.
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #64748b; padding: 1rem;'>
            <p>Short-Term Load Forecasting</p>
            <p><small>PyTorch and Streamlit | Weather from Open-Meteo | Demo load data</small></p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    os.makedirs("saved_models", exist_ok=True)
    main()
