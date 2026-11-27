import logging
logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')

import sys
import os
sys.path.append(os.getcwd())

import numpy as np
import time
import datetime
import random
import xarray as xr
import os
import pandas as pd
from tqdm import tqdm
import json as js
from Utils_Toocan import load_TOOCAN

import Utils_Import as UI
import Utils_Format as UF


def standardize_fill_values(ds, variable='DCS_number', old_fill_values=[-999, -998], new_fill_value=np.nan):
    for old_fill_value in old_fill_values:
        ds[variable] = ds[variable].where(ds[variable] != old_fill_value, new_fill_value)
    return ds

year = 2020
month = 12

if __name__ == "__main__":
    date = str(year) + UF.month_to_str(month)
    utils_dict = js.load(open('StringsAndPaths.json'))['TOOCAN']
    Toocan_Path = utils_dict["path"]
    #Regions = utils_dict["Regions"]
    Regions = ["AMERICA"]

    # ASCII Files
    data = []
    last_day = [0,31,28,31,30,31,30,31,31,30,31,30,31]
    if year%4==0:
        last_day[2]+=1
    for region in Regions:
        filetracking = Toocan_Path + region + "/" + str(year) + "/FileTracking_ASCII" + "/TOOCAN-" + region + "-" + date + "01-" + date + str(last_day[month]) + ".dat.gz"
        data.append(load_TOOCAN(filetracking, sel_active_LC=True))
    data = np.concatenate(data)

    logging.info(f"{len(data)} Samples of DCSs")
    logging.info(f"Number of labels: {len(np.unique([d.label for d in data]))}; selecting 3000 at random.")

    idx = sorted(random.sample(range(len(data)), k=min(3000, len(np.unique([d.label for d in data])))))
    labels = [d.label for i,d in enumerate(data) if i in idx]
    label2id = {}
    for id, l in zip(idx,labels):
        label2id[l] = id

    # NETCDF Files
    dir_nb = np.arange(1, last_day[month]+1).astype('str')
    CM_paths = []
    for region in Regions:
        for nb in dir_nb:
            rootpath = os.path.join(Toocan_Path, region, str(year), str(year) + "_" + UF.month_to_str(month) + "_" + nb.zfill(2))
            files = os.listdir(rootpath)
            files = list(map(lambda x: os.path.join(rootpath, x), files))
            CM_paths.append(files)
    ds_list = list()
    CM_paths = np.concatenate(CM_paths)
    
    ds_toocan = xr.open_mfdataset(CM_paths, decode_cf=False)
    ds_toocan = standardize_fill_values(ds_toocan)["DCS_number"].isel(time=slice(0,1487))
    ds_toocan['time'] = [time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t)) for t in ds_toocan['time'].values]
    
# LOADING PHYSICS
da_era5_u = UI.era5('u', year=2020, month=month, full=True, scale='hourly', raw=True)
da_era5_v = UI.era5('v', year=2020, month=month, full=True, scale='hourly', raw=True)

env_wind = pd.DataFrame({'MCS': 'test',
            'time': '0',
            'prof_U': [],
            'prof_V': [],
            'latitude': float,
            'longitude': float})
pressure_levels = pd.DataFrame(da_era5_u.coords['level'].values)

for t in tqdm(ds_toocan['time'].values, desc="Month "+str(month)):
    if datetime.datetime.strptime(t, '%Y-%m-%dT%H:%M:%S').minute == 30:
        continue
    alv_lab = np.unique(ds_toocan.sel(time=t).where(ds_toocan.sel(time=t) > 0).values)[:-1].astype(int)
    alv_lab = np.intersect1d(alv_lab, labels, assume_unique = True)
    for l in alv_lab:
        # get DCS ASCII file
        arg_l = label2id[l]
        DCS = data[arg_l]

        # get index for the corresponding timestep
        t_loc = datetime.datetime.strptime(t, '%Y-%m-%dT%H:%M:%S')
        t_sec = t_loc - datetime.datetime(1970, 1, 1)
        t_sec = t_sec.total_seconds()
        t_i = DCS.time_Init
        i = int((t_sec - t_i)/1800)
        
        # i>= 0  is needed to exclude the case i=-1, where the first frame with the MCS is at an half-hour
        if (i < len(DCS.clusters.lat)) & (i>=0):
            #OPENING DATA
            lat, lon = DCS.clusters.lat[i], DCS.clusters.lon[i]
            lat_sl = slice(lat + 2.5, lat - 2.5)
            lon_sl = slice((lon - 2.5)%360, (lon + 2.5)%360)
            da_era5_traj_u = da_era5_u.sel(time=t, latitude=lat_sl, longitude=lon_sl)
            da_era5_traj_v = da_era5_v.sel(time=t, latitude=lat_sl, longitude=lon_sl)

            #COMPUTING
            avg_u = da_era5_traj_u.mean(dim=['longitude', 'latitude'])['u'].values.tolist()
            avg_v = da_era5_traj_v.mean(dim=['longitude', 'latitude'])['v'].values.tolist()
            
            env_wind.loc[len(env_wind.index)] = [l,t, avg_u , avg_v, lat, lon ]

            del(da_era5_traj_u)
            del(da_era5_traj_v)

#OUTPUTING
pressure_levels.to_csv("/homedata/aaubel/TOOCAN_ERA_MeanWindDCSs/pressure_levels.csv")
env_wind.to_csv("/homedata/aaubel/TOOCAN_ERA_MeanWindDCSs/env_wind_"+date+".csv")