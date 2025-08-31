# In a new Jupyter Notebook cell

import xarray as xr
import glob
import os

# --- 1. Set up the paths ---
DATA_DIRECTORY = "/home/prasad/Desktop/Downscaling-of-Rainfall-Data-Over-Indian-Region-main/yearlyData"
OUTPUT_FILE = os.path.join(DATA_DIRECTORY, "IMD_Rainfall_Combined.nc")

# --- 2. Find all the yearly data files ---
search_pattern = os.path.join(DATA_DIRECTORY, "*.nc")
file_list = sorted(glob.glob(search_pattern))

if not file_list:
    print(f"Error: No .nc files found in the directory: {DATA_DIRECTORY}")
else:
    print(f"Found {len(file_list)} files to combine.")

    # --- 3. Open and Combine the files (CORRECTED LINE) ---
    # We simply remove the concat_dim argument. 'by_coords' is the default for combine.
    print("\nCombining files...")
    combined_dataset = xr.open_mfdataset(file_list, combine="by_coords")

    # --- 4. Save the combined dataset ---
    print(f"\nSaving the combined dataset to: {OUTPUT_FILE}")
    combined_dataset.to_netcdf(OUTPUT_FILE)

    print("\nDone! Your combined dataset is ready.")

    # --- 5. Verify the new file ---
    with xr.open_dataset(OUTPUT_FILE) as ds:
        print("\nVerification of the new file:")
        print(ds)

        # Example of how to access data with the correct UPPERCASE keys
        rainfall_data = ds["RAINFALL"].values
        print(
            f"\nSuccessfully accessed rainfall data with shape: {rainfall_data.shape}"
        )
