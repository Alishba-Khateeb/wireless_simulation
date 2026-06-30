import os
import glob
import pandas as pd
import numpy as np

def convert_client_data(rssi_dir, ap_dir, output_base_dir):
    """
    Converts separated 2D RSSI grids and AP locations into the standard 
    transmitters.csv and receivers.csv format for the Wireless Sim pipeline.
    """
    os.makedirs(output_base_dir, exist_ok=True)
    
    # 1. Look into the specific RSSI folder for the exportData files
    export_files = glob.glob(os.path.join(rssi_dir, 'exportData_*.csv'))
    
    if len(export_files) == 0:
        print(f"No exportData files found in {rssi_dir}. Please check your paths.")
        return

    for file_path in export_files:
        file_name = os.path.basename(file_path)
        # Extract the simulation ID (e.g., "1" from "exportData_1.csv")
        sim_id = file_name.replace('exportData_', '').replace('.csv', '')
        
        # Create a separate environment folder for each file inside the simulation's 'data' folder
        env_dir = os.path.join(output_base_dir, f'env_{sim_id}')
        os.makedirs(env_dir, exist_ok=True)
        
        # 2. Load the 2D RSSI Grid
        rssi_grid = pd.read_csv(file_path, header=None).values
        
        # 3. Look into the specific AP folder for the matching AP file
        ap_file = os.path.join(ap_dir, f'AP_locations_{sim_id}.csv')
        
        if not os.path.exists(ap_file):
            print(f"Warning: Could not find matching {ap_file}. Skipping env_{sim_id}.")
            continue
            
        aps = pd.read_csv(ap_file, header=None).values
        
        # 4. Format Transmitters
        tx_records = []
        tx_ids = []
        for idx, (ap_x, ap_y) in enumerate(aps):
            tx_id = f"tx_{idx}"
            tx_ids.append(tx_id)
            tx_records.append({
                "tx_id": tx_id,
                "x": ap_x,
                "y": ap_y,
                "z": 1.0,         # Default height
                "power": 20.0,    # Default Tx Power (dBm)
                "frequency": 2.4  # Default frequency (GHz)
            })
            
        # 5. Format Receivers (Unroll the 2D matrix into a 1D list)
        rx_records = []
        rows, cols = rssi_grid.shape
        for y in range(rows):
            for x in range(cols):
                rssi_val = rssi_grid[y, x]
                # Assuming the first AP is the primary one for the RSSI reading
                rx_records.append({
                    "x": x,
                    "y": y,
                    "z": 1.0,
                    "rssi": rssi_val,
                    "tx_id": tx_ids[0]  
                })
                
        # 6. Save the structured files to the pipeline's expected location
        pd.DataFrame(tx_records).to_csv(os.path.join(env_dir, 'transmitters.csv'), index=False)
        pd.DataFrame(rx_records).to_csv(os.path.join(env_dir, 'receivers.csv'), index=False)
        
        print(f"Successfully converted Environment {sim_id}")

if __name__ == "__main__":
    # --- UPDATE THESE PATHS TO MATCH YOUR FOLDERS ---
    
    # Where your exportData CSVs live
    RSSI_DIRECTORY = "Dataset_floor1/RSSI_Matrices" 
    
    # Where your AP_locations CSVs live
    AP_DIRECTORY = "Dataset_floor1/AP_Coordinates"
    
    # Where the pipeline expects the data to be dumped so it can train
    OUTPUT_PIPELINE_DIR = "data/client_dataset" 
    
    convert_client_data(RSSI_DIRECTORY, AP_DIRECTORY, OUTPUT_PIPELINE_DIR)