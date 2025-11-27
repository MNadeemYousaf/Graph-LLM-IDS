import pandas as pd
import glob
import os
import torch
import time

def check_gpu():
    print("="*60)
    print("Checking M1 GPU Availability (PyTorch)")
    print("="*60)
    if torch.backends.mps.is_available():
        print("✅ M1 GPU Detected (MPS Backend Available)")
    else:
        print("⚠️  No M1 GPU Detected. Running on CPU.")
    print("="*60)

# --- CONFIGURATION ---
# PASTE YOUR DATA DIRECTORY PATH HERE
DATA_PATH = "/Users/nadeemyousaf/Documents/PhD_documents/MTU Ireland PhD Apply/Publications/first-paper/CICIDS2017/TrafficLabelling " 
# ---------------------

def merge_csv_files(directory=DATA_PATH, output_filename="merged_data.csv"):
    output_file = os.path.join(directory, output_filename)
    print(f"\nScanning directory '{directory}' for CSV files...")
    
    # Check if path exists
    if not os.path.exists(directory):
        print(f"❌ Error: The directory '{directory}' does not exist.")
        return None
    
    # Find all CSV files
    csv_files = glob.glob(os.path.join(directory, "*.csv"))
    
    # Exclude the output file if it already exists to avoid recursive merging
    if os.path.join(directory, output_file) in csv_files:
        csv_files.remove(os.path.join(directory, output_file))
        
    if not csv_files:
        print("❌ No CSV files found to merge!")
        return None
        
    print(f"Found {len(csv_files)} CSV files:")
    for f in csv_files:
        print(f"  - {os.path.basename(f)}")
        
    print("\nMerging files...")
    start_time = time.time()
    
    # Read and concatenate
    # Using list comprehension for efficiency
    df_list = []
    for filename in csv_files:
        try:
            df = pd.read_csv(filename, encoding='latin1') # TrafficLabelling often has encoding issues
            
            # Check for IPs in the first file
            if not df_list:
                print(f"  Columns in first file: {list(df.columns)}")
                if ' Source IP' in df.columns: # Note the leading space often present
                    print("  ✅ Found ' Source IP' column.")
                    # Rename to standard
                    df.rename(columns={' Source IP': 'Source IP', ' Destination IP': 'Destination IP', ' Label': 'Label'}, inplace=True)
                elif 'Source IP' in df.columns:
                    print("  ✅ Found 'Source IP' column.")
                else:
                    print("  ⚠️ WARNING: 'Source IP' column NOT found in first file!")
            
            # Standardize columns for all files
            df.columns = df.columns.str.strip()
            
            df_list.append(df)
            print(f"  Loaded {filename} ({len(df)} rows)")
        except Exception as e:
            print(f"  ⚠️ Error loading {filename}: {e}")
            
    if not df_list:
        print("❌ Failed to load any dataframes.")
        return None
        
    merged_df = pd.concat(df_list, ignore_index=True)
    
    print(f"\n✅ Merged {len(df_list)} files.")
    print(f"Total Rows: {len(merged_df)}")
    print(f"Total Columns: {len(merged_df.columns)}")
    
    # Save to CSV
    print(f"Saving to {output_file}...")
    merged_df.to_csv(output_file, index=False)
    print("✅ Save Complete.")
    
    print(f"Time taken: {time.time() - start_time:.2f} seconds")
    return merged_df

    return merged_df

def clean_data(directory=DATA_PATH, filename="merged_data.csv", output_filename="cleaned_data.csv"):
    file_path = os.path.join(directory, filename)
    print(f"\nLoading data for cleaning: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"❌ Error: File {file_path} not found.")
        return None
        
    start_time = time.time()
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} rows.")
    
    # 1. Clean Column Names (Strip whitespace)
    df.columns = df.columns.str.strip()
    print("✅ Cleaned column names (stripped whitespace)")
    
    # 2. Handle Labels
    if 'Label' in df.columns:
        print("\nUnique Labels found:")
        print(df['Label'].value_counts())
        
        # Binary Classification: BENIGN = 0, Attack = 1
        print("\nEncoding Labels: BENIGN -> 0, Attack -> 1")
        df['Label'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
        
        print("Label Distribution after encoding:")
        print(df['Label'].value_counts())
    else:
        print("⚠️ 'Label' column not found!")
        
    # 3. Handle NaNs and Infinity
    # CIC-IDS-2017 often has Infinity values
    import numpy as np
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    initial_len = len(df)
    df.dropna(inplace=True)
    print(f"\nDropped {initial_len - len(df)} rows containing NaN or Infinity.")
    print(f"Final Dataset Size: {len(df)}")
    
    # Save
    output_path = os.path.join(directory, output_filename)
    print(f"Saving cleaned data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("✅ Cleaning Complete.")
    print(f"Time taken: {time.time() - start_time:.2f} seconds")
    return df

if __name__ == "__main__":
    # 1. Check GPU
    check_gpu()
    
    # 2. Merge Data
    merge_csv_files(DATA_PATH) 
    
    # 3. Clean Data
    clean_data(DATA_PATH)
