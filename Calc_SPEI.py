###############################################################
"""
This is a function to calculate SPEI based on AI
AI = P-PET, data as per AI***.nc
**************************************************************
Method Reference: 
A multiscalar drought index sensitive to global warming: The standardized precipitation evapotranspiration index
Vicente-Serrano, Sergio M., Beguería, Santiago, López-Moreno, Juan I., 2010 Journal of Climate
**************************************************************
Question to Rong Gan
ganrong10@gmail.com
"""
###############################################################

### import packages ###
import sys
import numpy as np
import glob
import netCDF4
import xarray as xr
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
import os
from netCDF4 import Dataset
import statistics as stats
import math

### SPEI calculation function ###
def cal_spei(p_var):
    '''SPEI classical refer to Abramowitz and Stegun (1965)'''
    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308
    W = math.sqrt((-2)*np.log(p_var))
    spei_out = W - (c0+c1*W+c2*W**2)/(1+d1*W+d2*W**2+d3*W**3)
    return(spei_out)
### SPEI calculation function ###
def func_SPEI(ax,scale,start_yr,calib_start_yr,calib_end_yr):
    """
    *** INPUT to use this function ***
      x:       data array, np.nan allowed
      scale:   1,3,6,9,12,24,48-month scaled SPEI
      st_yr:   start year of x
      c_st_yr: calibration start year
      c_ed_yr: calibration end   year
    """
    '''convert to 1,3,6,,9,12,24,48 moving sums'''
    x  = np.convolve(ax,np.ones(scale,dtype=int),'valid')
    x  = np.hstack((np.zeros(scale-1) + np.nan, x)) # add nan to complete the length of the time series
    '''select calibration period'''
    dd = x[(calib_start_yr-start_yr)*12:(calib_end_yr+1-start_yr)*12]
    dx = dd[~np.isnan(dd)]
    sorted_dx = sorted(dx)
    N = len(dx)
    if N>=30*12: #! at least 30-50 years data needed
        '''Frequency estimator refer to [Hosking,1990]'''
        Fj = (np.array(range(1,N+1))-0.35)/N
        '''PWMs (Probability-Weighted Moments) of the order [s=0,1,2,3]'''
        w0 = stats.mean(sorted_dx)
        w1 = np.mean((1-np.array(Fj))**1*sorted_dx)
        w2 = np.mean((1-np.array(Fj))**2*sorted_dx)
        w3 = np.mean((1-np.array(Fj))**3*sorted_dx)
        '''L moments of the D series based on PWMs'''
        l1 = w0
        l2 = w0 - 2  * w1
        l3 = w0 - 6  * w1 + 6  * w2
        l4 = w0 - 12 * w1 + 30 * w2 - 20 * w3
        '''L skewness as tou_3, L kurtosis as tou_4'''
        tou_3 = l3/l2
        tou_4 = l4/l2
        '''
           Parameter of Pearson III distribution refer to [Singh,1993]
           alpha  = scale
           beta   = shape
           gamma  = origin
        '''
        beta  = (2*w1-w0)/(6*w1-w0-6*w2)
        alpha = (w0-2*w1)*beta/(math.gamma(1+1/beta)*math.gamma(1-1/beta))
        gamma = w0-alpha*math.gamma(1+1/beta)*math.gamma(1-1/beta)
        '''Probability density function of a 3-par log-logistic distributed variable'''
        fx = beta/alpha*((x-gamma)/alpha)**(beta-1)*((1+((x-gamma)/alpha)**beta)**(-2))
        '''Probability distribution function (log-logistic distribution)'''
        Fx = (1+(alpha/(x-gamma))**beta)**(-1)
        '''
           P is the probability of exceeding a determined D value
           P = 1 - F(x)
           If P > 0.5:
           [P is replaced by 1-P, and the sign of the resultant SPEI is reversed]
        '''
        P_in = 1-Fx
        SPEI = np.array(list(map(lambda x : cal_spei(x) if x<=0.5 else cal_spei(1-x)*-1, P_in)))
    else:
        SPEI = np.zeros(len(ax))+np.nan
    return SPEI


#######################################
### main function: INPUT and OUTPUT ###
# def function_calc_SPEI(scale,dt_st_yr,clb_st_yr,clb_ed_yr,exprmt,rlzn,in_dir,out_dir):
def function_calc_SPEI(scale,dt_st_yr,clb_st_yr,clb_ed_yr,exprmt,in_dir,out_dir):
    ##########################
    """   main function    """
    ##########################
    scale             = int(scale)
    data_start_year   = int(dt_st_yr)
    clib_start_year   = int(clb_st_yr)
    clib_end_year     = int(clb_ed_yr)

    exprmt   = exprmt # ['ssp585','ssp370','ssp245','ssp126'] 
    # rlzn     = rlzn   # ['r1i1p1f1','r2i1p1f1','r1i1p1f2']

    '''output folder path'''
    out_dir  = os.path.join(out_dir,'SPEI',exprmt) #'F:\data\CMIP6\AI_Output\SPEI'
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    '''input file'''
    ai_s     = glob.glob(os.path.join(in_dir,exprmt,'*.nc'))

    ################################
    '''loop through AI file list'''
    ################################
    Nf = len(ai_s)
    for im, ai_fp in enumerate(ai_s):
        fn = ai_fp.split("\\")
        '''*** prepare data for SPEI ***'''
        '''output file name'''
        out_fn = fn[-1].replace('AI', 'SPEI'+'_'+str(scale)+'mon', 1)
        out_fp = os.path.join(out_dir,out_fn)

        if os.path.exists(out_fp):
            print('Already have: '+out_fp)
        else:
            """ input file prep """
            print('Start SPEI calculation for: '+ai_fp)
            aix        = xr.open_dataset(ai_fp)
            aix        = aix.where(aix['lat']>-60)
            aix_stack  = aix['AI'].stack(point=('lat', 'lon')).groupby('point')

            """*** Calcuate SPEI ***"""
            spei = xr.apply_ufunc(func_SPEI,                          # function name
                                  aix_stack,                          # target data array
                                  input_core_dims  = [['time']],      # input  dimention
                                  output_core_dims = [['time']],      # output dimention
                                  kwargs = {"scale"         :scale,   # scale as [int] 1, 3, 6, 9, 12, 24, 36, 48 months moving sums
                                            "start_yr"      :data_start_year,    # data start year from Jan
                                            "calib_start_yr":clib_start_year,    # calibration start year for [Three parameter Pearson III distribution] parameter
                                            "calib_end_yr"  :clib_end_year},     # calibration end   year for [calibration start year for Log parameter] parameter
                                  dask   =  'allowed',                # allow dask to parralel
                                  vectorize = True)
            spei = spei.unstack('point')
            spei.to_dataset(name='SPEI').to_netcdf(out_fp, encoding = spei.encoding.update({'zlib':True,'complevel':4}))
            print('['+str(im)+'th file of '+str(Nf)+'] '+'-- Completed: '+out_fp)

if __name__ == "__main__":
    result = function_calc_SPEI(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6],sys.argv[7])
	# result = function_calc_SPEI(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6],sys.argv[7],sys.argv[8])

#########################################################################################################################################################
# example: how to run this code in cmd, built on python 3.7.9
# in cmd: python Calc_SPEI.py 1 1850 1980 2014 hist-nat r1i1p1f1 R:\Data\CMIP6_processed4pet\AI R:\Data\CMIP6_processed4pet
#                           [1] [2]  [3]  [4]  [5]      [6]      [7]                            [8]
# in cmd: python Calc_SPEI.py 1 1850 1980 2014 hist-nat R:\Data\CMIP6_processed4pet\AI R:\Data\CMIP6_processed4pet
#                           [1] [2]  [3]  [4]  [5]      [6]                            [7]