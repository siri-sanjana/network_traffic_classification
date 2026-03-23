import pandas as pd
from scipy.io import arff
import os

# --- CONFIGURATION ---
DATASET_DIR = "dataset/Scenario A2-ARFF"
OUTPUT_DIR = "dataset/processed"
TIMEFRAMES = [15, 30, 60, 120]

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


def convert_and_merge(timeframe):
    vpn_file = f"{DATASET_DIR}/TimeBasedFeatures-Dataset-{timeframe}s-VPN.arff"
    novpn_file = f"{DATASET_DIR}/TimeBasedFeatures-Dataset-{timeframe}s-NO-VPN.arff"
    output_file = f"{OUTPUT_DIR}/traffic_{timeframe}s.csv"

    print(f"Processing {timeframe}s timeframe...")

    try:
        # Load VPN data
        data_vpn, _ = arff.loadarff(vpn_file)
        df_vpn = pd.DataFrame(data_vpn)

        # Load NO-VPN data
        data_novpn, _ = arff.loadarff(novpn_file)
        df_novpn = pd.DataFrame(data_novpn)

        # Clean byte strings
        for df in [df_vpn, df_novpn]:
            for col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].str.decode("utf-8")

        # Combine
        combined_df = pd.concat([df_vpn, df_novpn], ignore_index=True)

        # Save
        combined_df.to_csv(output_file, index=False)
        print(f"Created: {output_file} ({len(combined_df)} rows)")
        return True
    except Exception as e:
        print(f"Error for {timeframe}s: {e}")
        return False


for tf in TIMEFRAMES:
    convert_and_merge(tf)

print("\nDone! All processed files are in:", OUTPUT_DIR)
