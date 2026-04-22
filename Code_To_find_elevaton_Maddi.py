#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan  7 11:28:05 2026

@author: muskanshinde
"""

import os
import glob
import csv
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable
#from plotly.subplots import make_subplots
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from scipy.interpolate import CubicSpline, RectBivariateSpline, griddata
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.coordinates import EarthLocation, SkyCoord, AltAz, get_sun, solar_system_ephemeris
import astropy.units as u
from datetime import datetime, timedelta
import pytz
#from barycorrpy import get_BC_vel

#import parameters  # your custom module

location = EarthLocation.of_site('observatoire de haute provence')
proxima_cen = SkyCoord.from_name('Mira')

# Check if the year is leap 
def is_leap_year(year): return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
# Generate all dates in a given year, every 5 minutes
def generate_hourly_dates_for_year(year):
    start = datetime(year, 1, 1)
    n = 20 #(366 if is_leap_year(year) else 365) * 24 * 12 
    return [(start + timedelta(minutes=5 * i)).strftime("%Y-%m-%dT%H:%M:%S") for i in range(n)]

original_dates = ["2025-10-02T03:00:00", "2025-10-02T04:00:00", "2025-10-02T05:00:00", "2025-10-02T06:00:00"]#generate_hourly_dates_for_year(2028)

# Compute airmass from zenith
def airmass_zenith(zenith_deg):
    secz = 1 / np.cos(np.deg2rad(zenith_deg))
    return secz * (1 - 0.0012 * (secz - 1))

# Compute the airmass for a given date or list of dates
def airmass(dates):
    times = Time(dates, format='isot', scale='utc')
    alt = proxima_cen.transform_to(AltAz(obstime=times, location=location)).alt
    zenith = 90 * u.deg - alt
    return alt, zenith, airmass_zenith(zenith.deg)

altitudes, zeniths, airmass = airmass(original_dates)
zenith_distances = 90 * u.deg - altitudes

# Plotting the altitudes
obsDate=Time(original_dates, format='isot', scale='utc')#+ TimeDelta(3600, format='sec')
until = -1
plt.figure(figsize=(10, 6))
plt.plot(obsDate.datetime[:until], altitudes.deg[:until], marker='o', linestyle='-')
plt.xlabel('Observation date and time (UTC)')
plt.ylabel('Altitude (degrees)')
plt.title('Altitude of Proxima Centauri over observation dates')
plt.grid(True)
plt.show()

# Plotting the zenith distances
plt.figure(figsize=(10, 6))
plt.plot(obsDate.datetime[:until], zenith_distances.deg[:until], marker='o', linestyle='-')
plt.xlabel('Observation date and time (UTC)')
plt.ylabel('Zenith distance (degrees)')
plt.title('Zenith distance of Proxima Centauri over observation dates')
plt.grid(True)
plt.show()

# Example usage:
objectsDate=Time(original_dates, format='isot', scale='utc')+ TimeDelta(3600, format='sec')
plt.figure(figsize=(10, 6))
plt.plot(obsDate.datetime,airmass, marker='o', linestyle='-')
#plt.axhline(2,color='red')
#plt.axhline(1.8,color='red')
plt.xlabel('Observation date and time (UTC)')
plt.ylabel('Airmass')
plt.title('Airmass of Proxima Centauri over observation dates')
plt.grid(True)
plt.show()