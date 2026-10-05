import os
import sys
import time
import datetime
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from RegimeSystem.model.train import prepare_dataset, SEQ_LEN, MODEL_PATH

import subprocess

def clear_console():
    subprocess.run('cls' if os.name == 'nt' else 'clear', shell=False,
                   check=False, capture_output=True)

def predict_live_loop():
    print("=== NIFTY Volatility Regime Predictor (Live Dashboard) ===")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Please run model/train.py first.")
        return

    print("Loading Model...")
    try:
        model = load_model(MODEL_PATH)
        print("Model Loaded Successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    print("Starting Live Loop (Refresh every 60s)...")
    
    while True:
        try:
            # Refresh Data
            # For this MVP, we re-run the full fetch pipeline to ensure we get the latest intraday candle
            # In a highly optimized system, we would just fetch the latest candle and append to buffer.
            # But fetching 2000 daily candles is cheap (<1 sec).
            
            X, y, scaler = prepare_dataset()
            
            if X is None or len(X) == 0:
                print("Warning: Failed to fetch data. Retrying in 60s...")
                time.sleep(60)
                continue

            # Take the last available sequence (Most recent market state)
            last_sequence = X[-1].reshape(1, SEQ_LEN, -1)
            
            # Predict — model is 3-class softmax: [P(LOW_VOL), P(NORMAL), P(EXPANSION)]
            probs = model.predict(last_sequence, verbose=0)[0]
            p_low_vol   = float(probs[0])   # Class 0: LOW_VOL  (max IV next 5d < 10%)
            p_normal    = float(probs[1])   # Class 1: NORMAL   (10% ≤ max IV < 15%)
            p_expansion = float(probs[2])   # Class 2: EXPANSION (max IV ≥ 15%)
            pred_class  = int(probs.argmax())

            # Strategy Logic — keyed on P(EXPANSION) as the vol-risk signal
            regime   = "Neutral"
            strategy = "Calendars / Balanced"

            if p_expansion < 0.30 and p_low_vol > 0.40:
                regime   = "Short Volatility"
                strategy = "Sell Strangles / Iron Condors"
            elif p_expansion > 0.55:
                regime   = "Long Gamma"
                strategy = "Buy Straddles / Backspreads"

            class_labels = ["LOW_VOL", "NORMAL", "EXPANSION"]

            # Dashboard Display
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            clear_console()
            print("==================================================")
            print(f"   NIFTY REGIME PREDICTOR (LSTM) | {timestamp}")
            print("==================================================")
            print(f"  P(LOW_VOL)   : {p_low_vol:.4f}  ({p_low_vol*100:.1f}%)")
            print(f"  P(NORMAL)    : {p_normal:.4f}  ({p_normal*100:.1f}%)")
            print(f"  P(EXPANSION) : {p_expansion:.4f}  ({p_expansion*100:.1f}%)")
            print(f"  Predicted    : {class_labels[pred_class]}")
            print("--------------------------------------------------")
            print(f"REGIME   : [{regime.upper()}]")
            print(f"STRATEGY : {strategy}")
            print("--------------------------------------------------")
            print("Updates every 60 seconds... (Ctrl+C to Stop)")
            
        except KeyboardInterrupt:
            print("\nStopping...")
            break
        except Exception as e:
            print(f"Error in loop: {e}")
            
        time.sleep(60)

if __name__ == "__main__":
    predict_live_loop()
