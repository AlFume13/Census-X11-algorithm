# -*- coding: utf-8 -*-
"""
Created on Wed Jan 22 13:55:18 2025

@author: Corentin Subirade
"""

import sys
sys.path.append("D:\Danielsfj\hubert\IleYeu\X11_python_shared_version")
import numpy as np
import pandas as pd
from X11_functions import temporal_decomp_V2_7_x11
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom <= 0 for slice.")
np.seterr(invalid='ignore')

def process_pixel(args):
    pixel_values, block_dates, start_row, i, j = args

    # Skip pixels with no valid data
    if np.all(np.isnan(pixel_values)):
        return None, start_row + i, j

    # Build the time_series DataFrame
    time_series = [{"Date": block_dates[t], "pCO2w": pixel_values[t]} for t in range(len(block_dates))]
    ts_data = pd.DataFrame(time_series)

    # Analyze the time series using temporal decomposition
    try:
        results = temporal_decomp_V2_7_x11(
            values=ts_data['pCO2w'].tolist(),
            dates=pd.to_datetime(ts_data['Date']), 
            time_frequency='MONTHLY',
            filter_outlier=True,
            overall_cutoff=50,
            out_limit=3,
            perc_month_limit=50,
            var_stationary=False,
            lin_interpol=False,
            cutoff_fill=30,
            season_test=True
        )
        
        return (results, start_row + i, j)
    
    except Exception as e:
        print(f"Error processing pixel ({start_row + i}, {j}): {e}")
        return None, start_row + i, j
