# -*- coding: utf-8 -*-
"""
Created on Tue Feb 18 14:04:01 2025

@author: Corentin Subirade
"""
#import sys
#sys.modules[__name__].__dict__.clear()

import sys
sys.path.append("/work2/backups/x11_coden")
from tqdm import tqdm
import os
import numpy as np
import pandas as pd
import xarray as xr
import gc
np.seterr(invalid='ignore')
from multiprocessing import Pool
from helpers import process_pixel
import multiprocessing

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Define the directory containing the NetCDF files (files have to start with "YYYYMM_")
input_folder = "/work2/backups/pco2"   # 300m resolution

# Define the block size (number of rows to load and process at a time)
block_size = 108

# Define automatically the number of cores to use for the multiprecessing (3/4 of the cores in this example)
total_cores = multiprocessing.cpu_count()
selected_cores = max(1, int(total_cores * 3 / 4))-10  # Ensure at least 1 core is used

# Define output folder
output_folder = "/work2/backups/X11_results_pco2_2010_2020"
os.makedirs(output_folder, exist_ok=True)
filename = os.path.join(output_folder, "X11_results.nc")


    
    #%% Open one NetCDF file in the folder to determine dimensions
    
if __name__ == "__main__":
    
    sample_file = sorted([f for f in os.listdir(input_folder) if f.endswith(".nc")])[0]
    with xr.open_dataset(os.path.join(input_folder, sample_file)) as ds:
        nrows, ncols = ds.dims['lat'], ds.dims['lon']
        lon = ds['lon'].values  # Extract longitude values
        lat = ds['lat'].values  # Extract latitude values
        ntime = len([f for f in os.listdir(input_folder) if f.endswith(".nc")])  # Total time steps


    
    #%% Step 1: Preallocate Empty NetCDF File and save them in the output directory
    
    # Create an xarray Dataset with NaN-filled variables
    ds_out = xr.Dataset(
        {
            "seasonal_variance": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "interannual_variance": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "residual_variance": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "var_x": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "var_coeff": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "RC_seasonal_kendall_18": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "RC_seasonal_kendall_19": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            "prob_sen_slope": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
        },
        coords={
            "lon": (["lon"], lon),
            "lat": (["lat"], lat),
        },
        attrs={
            "description": "Results from X11 temporal decomposition analysis in python of OLCI SPM 900m resolution in Europe",
        },
    )
    
    # Save initial empty NetCDF file
    comp = dict(zlib=True, complevel=5)
    encoding = {var: comp for var in ds_out.data_vars}
    ds_out.to_netcdf(filename, format="NETCDF4", encoding=encoding)
    print(f"Empty NetCDF file created at {filename}")

    

    # Get sorted list of NetCDF files (assuming filenames contain dates)
    sorted_files = sorted([f for f in os.listdir(input_folder) if f.endswith(".nc")])
    time_stamps = [pd.to_datetime(f[5:11], format="%Y%m").strftime("%Y%m") for f in sorted_files]

    # Create an empty NetCDF file for each time step
    #for t, time_str in enumerate(time_stamps):
        time_filename = os.path.join(output_folder, f"{time_str}_X11_results.nc")
    
        # Create dataset structure for this time step
        ds_time = xr.Dataset(
            {
                "seasonal_signal": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
                "interannual_signal": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
                "residual_signal": (["lat", "lon"], np.full((nrows, ncols), np.nan, dtype=np.float32)),
            },
            coords={
                "lon": (["lon"], lon),
                "lat": (["lat"], lat),
            },
            attrs={
                "description": f"Time-series decomposition at time step {time_str} for OLCI SPM data",
            },
        )
    
        # Save initial empty NetCDF file
        comp = dict(zlib=True, complevel=5)
        encoding = {var: comp for var in ds_time.data_vars}
        ds_time.to_netcdf(time_filename, format="NETCDF4", encoding=encoding)
        print(f"Created empty NetCDF for time step {time_str}: {time_filename}")



    #%% Step 2: Process in Chunks and Write Incrementally    
    
    for start_row in tqdm(range(0, nrows, block_size), desc="Processing Blocks"):
        end_row = min(start_row + block_size, nrows);
        
        # Create a 3D matrix for the block (time, block_size, ncols)
        block_data = np.full((ntime, end_row - start_row, ncols), np.nan)
        block_dates = []
    
        # Load data for all time steps into the block
        for t, file_name in enumerate(sorted(os.listdir(input_folder))):            
            if file_name.endswith(".nc"):
                file_path = os.path.join(input_folder, file_name);
                
                # Extract the date from the file name
                date_str = file_name[5:11];
                timestamp = pd.to_datetime(date_str, format="%Y%m") + pd.DateOffset(days=14);
                block_dates.append(timestamp);
                
                # Load data for the block of rows
                with xr.open_dataset(file_path) as ds:
                    #print(ds)
                    block_data[t, :, :] = ds.isel(lat=slice(start_row, end_row)).to_array().values[0]
    
        # Prepare arguments for multiprocessing
        args = [(block_data[:, i, j], block_dates, start_row, i, j)
                for i in range(end_row - start_row)
                for j in range(ncols)]

        # Use multiprocessing to process pixels in parallel
        with Pool(selected_cores) as pool: # Change 30 to the number of cores that you want to use
            results = pool.map(process_pixel, args)
        
        # Create small matrices to hold chunk results
        seasonal_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        interannual_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        residual_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        var_x_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        var_coeff_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        RC_season_kendall_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        p_value_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        RC_season_kendall_v2_chunk = np.full((end_row - start_row, ncols), np.nan, dtype=np.float32)
        
        # Create 3D matrices to hold chunk results (ntime, block_size, ncols)
        seasonal_chunk_time = np.full((ntime, end_row - start_row, ncols), np.nan, dtype=np.float32)
        interannual_chunk_time = np.full((ntime, end_row - start_row, ncols), np.nan, dtype=np.float32)
        residual_chunk_time = np.full((ntime, end_row - start_row, ncols), np.nan, dtype=np.float32)
        
        # Update chunk matrices with results
        for result, row, col in results:
            if row is not None and col is not None and result is not None:         
                seasonal_chunk[row - start_row, col] = result['0_variance_due_to_Seasonal_signal']
                interannual_chunk[row - start_row, col] = result['1_variance_due_to_Interannual_signal']
                residual_chunk[row - start_row, col] = result['2_variance_due_to_Residual_signal']
                var_x_chunk[row - start_row, col] = result['4_var_X']
                var_coeff_chunk[row - start_row, col] = result['5_var_coeff']
                if not np.isnan(result['0_variance_due_to_Seasonal_signal']):
                    RC_season_kendall_v2_chunk[row - start_row, col] = result['19_Kendall_Sen_analyses_on_Seasonal_signal']['Rate_of_change_in_percentage_per_time']
                    p_value_chunk[row - start_row, col] = result['19_Kendall_Sen_analyses_on_Seasonal_signal']['prob_Sen_slope']
                    RC_season_kendall_chunk[row - start_row, col] = result['18_Kendall_Sen_analyses_on_Interannual_signal']['Rate_of_change_of_annual_values_in_percentage_per_time']
                    seasonal_chunk_time[:, row - start_row, col] = result["9_Seasonal_signal"]
                    interannual_chunk_time[:, row - start_row, col] = result["10_Interannual_signal"]
                    residual_chunk_time[:, row - start_row, col] = result["11_Residual_signal"]

        # Open NetCDF and write the processed chunk
        with xr.open_dataset(filename, mode='r+') as ds_out:
            ds_out["seasonal_variance"][start_row:end_row, :] = seasonal_chunk
            ds_out["interannual_variance"][start_row:end_row, :] = interannual_chunk
            ds_out["residual_variance"][start_row:end_row, :] = residual_chunk
            ds_out["var_x"][start_row:end_row, :] = var_x_chunk
            ds_out["var_coeff"][start_row:end_row, :] = var_coeff_chunk
            ds_out["RC_seasonal_kendall_18"][start_row:end_row, :] = RC_season_kendall_chunk
            ds_out["prob_sen_slope"][start_row:end_row, :] = p_value_chunk
            ds_out["RC_seasonal_kendall_19"][start_row:end_row, :] = RC_season_kendall_v2_chunk
            ds_out.to_netcdf(filename, mode='a')
        
        # Now, open each NetCDF file **once** and write the full chunk in batch
        for t, time_str in enumerate(time_stamps):
            time_filename = os.path.join(output_folder, f"{time_str}_X11_results.nc")
        
            with xr.open_dataset(time_filename, mode="r+") as ds_time:
                ds_time["seasonal_signal"][start_row:end_row, :] = seasonal_chunk_time[t, :, :]
                ds_time["interannual_signal"][start_row:end_row, :] = interannual_chunk_time[t, :, :]
                ds_time["residual_signal"][start_row:end_row, :] = residual_chunk_time[t, :, :]
                ds_time.to_netcdf(time_filename, mode="a")  # Save all at once
                    
        # Clear memory for the block
        del block_data
        # Explicitly delete chunk matrices
        del seasonal_chunk, interannual_chunk, residual_chunk
        del var_x_chunk, var_coeff_chunk, RC_season_kendall_chunk
        del p_value_chunk, RC_season_kendall_v2_chunk
        del seasonal_chunk_time, interannual_chunk_time, residual_chunk_time
        gc.collect()
    
    
