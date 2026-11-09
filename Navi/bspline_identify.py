"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import matplotlib
import seaborn as sns
import os
import yaml
import pickle
from scipy.interpolate import bisplrep, bisplev
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from Utilita.pathDefinition import get_path

from Utilita.console_logger import subblock_print

fontsize_base = 20
cmap = sns.color_palette("coolwarm", as_cmap=True)

labels_dict = {
    'STW'       : 'STW [kts]',
    'CO2rate'   : 'CO2rate [tCO2/h]',
    'leeway'    : 'Leeway [kts]',
    'Hs'        : 'Hs [m]',
    'Vw'        : 'Wind magnitude [kts]',
}

# VISIR paths
navi_namelist_path = get_path('navi_namelist')
navi_base_path     = get_path('navi_models')
navi_LUT_path      = navi_base_path + 'LUT'
navi_bspline_path  = navi_base_path + 'Bspline_models'
# print(navi_namelist_path, '\n',navi_base_path,'\n', navi_LUT_path, '\n',navi_bspline_path)

# select only integer loads from df
get_loads_list = lambda df_: df_.Load.astype(int).unique()

def fit_and_get_bspline(df, vessel_type):
    """
    Function that given a dataframe returns a dictionary containing the fitted bsplines.
    Dictionary keys are STW and CO2rate if Load is a column in df, STW and leeway otherwise.
    Mandatory CASE SENSITIVE columns in df:
        . for MOTOR:
            Hs, alpha, Load, STW, CO2rate
        
        . for SAIL:
            Vw, alpha, STW, leeway
    """

    # todo add checks on columns
    regressors = {}
    if vessel_type == 'motor':
        loads_list = get_loads_list(df)
        for dep_var in ['STW', 'CO2rate']:
            regressors[dep_var] = {}
            # for motorboats train a regressor for each load
            # get input data
            x_dict = {ld: df.loc[df.Load == ld, 'alpha'].values.tolist() for ld in loads_list}
            y_dict = {ld: df.loc[df.Load == ld, 'Hs'].values.tolist() for ld in loads_list}
            z_dict = {ld: df.loc[df.Load == ld, dep_var].values.tolist() for ld in loads_list}  
            # fit and store regressor
            regressors[dep_var] = {ld: bisplrep(x_dict[ld], y_dict[ld], z_dict[ld]) for ld in loads_list}
    else:
        for dep_var in ['STW', 'leeway']:
            regressors[dep_var] = {}
            # get input data
            x = df.alpha.values.tolist()
            y = df.Vw.values.tolist()
            z = df[dep_var].values.tolist()
            # fit and store regressor
            regressors[dep_var] = bisplrep(x, y, z)
    return regressors


def plot_pred_obs(regressors_dict, vessel_type, lut_df):#, xrangeL=np.linspace(0, 12, 5), xrangeR=np.linspace(-.2, .8, 4)):
    # plot stw/leeway or CO2rate
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7))
    monofont = {'fontname':'Monospace'}
    if vessel_type == 'sail':
        
        # plot stw
        yobs = lut_df['STW'].values

        ypred = [bisplev(al, vw, regressors_dict['STW']) for al, vw in zip(lut_df.alpha, lut_df.Vw)]
        
        r2tr = r2_score(yobs, ypred)
        rmsetr = mean_squared_error(yobs, ypred, squared=False)        

        concatlistL = list(yobs)+list(ypred)
        minVl, maxVl = np.min(concatlistL), np.max(concatlistL)
        xrangeL = np.linspace(minVl - minVl*.1, maxVl+ maxVl*.1, 2)

        # fig.suptitle(f'Scores for {ship_id.upper()} NN on {yVar}\n{params}', fontsize=fontsize-6)
        fig.suptitle(f'Scores for sailboat Bspline', fontsize=fontsize_base+6)
        # ax1.set_title('TRAINING', fontsize=fontsize+4)
        ax1.grid(zorder=1, linestyle=":")
        ax1.scatter(yobs, ypred, s=200)
        ax1.plot(xrangeL, xrangeL, 'r:')

        xtxtL = ax1.get_xticks()[1]
        ytxtL = ax1.get_yticks()[-3]
        # print(xtxt, ytxt)
        # plt.plot(np.linspace(0, 1, 10), np.linspace(0, 1, 10), 'r:')
        ax1.set_xlabel('observerd STW [kts]', fontsize=fontsize_base+2)
        
        # ax1.set_xticks(xrangeL)
        # ax1.set_yticks(xrangeL)

        xtxtL = ax1.get_xticks()[1]
        ytxtL = ax1.get_yticks()[-3]

        # ax2.set_xticks(xrangeR)
        # ax2.set_yticks(xrangeR)

        # ax1.set_ytickslabels(ax1.get_yticks(), fontsize=fontsize-2)

        ax1.tick_params(axis='both', which='major', labelsize=fontsize_base)

        ax1.set_ylabel('predicted STW [kts]', fontsize=fontsize_base+2)
        ax1.text(np.min(xrangeL), np.max(xrangeL), 'N    = %d\nR2   = %.3f \nRMSE = %.3f' % (len(yobs), r2tr, rmsetr), fontsize=fontsize_base-2, va='top', **monofont)
        # plot test set
        yobsl = lut_df['leeway'].values
        # yobs = y
        # ypred = mlpr.predict(X)
        ypredl = [bisplev(al, vw, regressors_dict['leeway']) for al, vw in zip(lut_df.alpha, lut_df.Vw)]


        concatlistR = list(yobsl)+list(ypredl)
        minVr, maxVr = np.min(concatlistR), np.max(concatlistR)
        xrangeR = np.linspace(minVr - minVr*.1, maxVr + maxVr*.1, 2)

        r2ts = r2_score(yobsl, ypredl)
        rmsets = mean_squared_error(yobsl, ypredl, squared=False)
        
        # ax2.set_title('TEST', fontsize=fontsize+4)
        ax2.grid(zorder=1, linestyle=":")
        ax2.scatter(yobsl, ypredl,  s=200)
        ax2.plot(xrangeR, xrangeR, 'r:')

        xtxtR = ax2.get_xticks()[0]
        ytxtR = ax2.get_yticks()[-2]
        
        # plt.plot(np.linspace(0, 1, 10), np.linspace(0, 1, 10), 'r:')
        ax2.set_xlabel('observerd Leeway [kts]', fontsize=fontsize_base+2)
        ax2.set_ylabel('predicted Leeway [kts]', fontsize=fontsize_base+2)
        ax2.tick_params(axis='both', which='major', labelsize=fontsize_base)
        ax2.text(np.min(xrangeR), np.max(xrangeR), 'N    = %d\nR2   = %.3f \nRMSE = %.3f' % (len(yobsl), r2ts, rmsets), fontsize=fontsize_base-2,va='top', **monofont)
    else:
        # plot stw
        # print('motor')
        yobs, ypred = [], []
        for ld in get_loads_list(lut_df):
            dd_tmp = lut_df[lut_df.Load == ld].copy()
            yobs  = yobs + list(dd_tmp.STW)
            ypred = ypred + [bisplev(al, vw, regressors_dict['STW'][ld]) for al, vw in zip(dd_tmp.alpha, dd_tmp.Hs)]

        # yobs = lut_df['STW'].values.tolist()
        # yobs = y
        # ypred = mlpr.predict(X)
        # ypred = [bisplev(al, vw, regressors_dict['STW'][ship_id]) for al, vw in zip(lut_df.alpha, lut_df.Hs)]
        
        r2tr = r2_score(yobs, ypred)
        rmsetr = mean_squared_error(yobs, ypred, squared=False)        

        concatlistL = list(yobs)+list(ypred)
        minVl, maxVl = np.min(concatlistL), np.max(concatlistL)
        xrangeL = np.linspace(minVl - minVl*.1, maxVl + maxVl*.1, 2)

        # fig.suptitle(f'Scores for {ship_id.upper()} NN on {yVar}\n{params}', fontsize=fontsize-6)
        fig.suptitle(f'Scores for motorboat Bspline', fontsize=fontsize_base+6)
        # ax1.set_title('TRAINING', fontsize=fontsize+4)
        ax1.grid(zorder=1, linestyle=":")
        ax1.scatter(yobs, ypred, s=200)
        ax1.plot(xrangeL, xrangeL, 'r:')

        xtxtL = ax1.get_xticks()[1]
        ytxtL = ax1.get_yticks()[-3]
        # print(xtxt, ytxt)
        # plt.plot(np.linspace(0, 1, 10), np.linspace(0, 1, 10), 'r:')
        ax1.set_xlabel('observerd STW [kts]', fontsize=fontsize_base+2)
        # ax1.set_xticks(xrangeL)
        # ax1.set_yticks(xrangeL)

        xtxtL = ax1.get_xticks()[1]
        ytxtL = ax1.get_yticks()[-3]

        # ax2.set_xticks(xrangeR)
        # ax2.set_yticks(xrangeR)


        # ax1.set_ytickslabels(ax1.get_yticks(), fontsize=fontsize-2)

        ax1.tick_params(axis='both', which='major', labelsize=fontsize_base)

        ax1.set_ylabel('predicted STW [kts]', fontsize=fontsize_base+2)
        ax1.text(np.min(xrangeL), np.max(xrangeL), 'N    = %d\nR2   = %.3f \nRMSE = %.3f' % (len(yobs), r2tr, rmsetr), fontsize=fontsize_base-2, va='top', **monofont)
        # plot test set
        yobsl, ypredl = [], []
        for ld in get_loads_list(lut_df):
            dd_tmp = lut_df[lut_df.Load == ld].copy()
            yobsl  = yobsl + list(dd_tmp.CO2rate)
            ypredl = ypredl + [bisplev(al, vw, regressors_dict['CO2rate'][ld]) for al, vw in zip(dd_tmp.alpha, dd_tmp.Hs)]

        concatlistR = list(yobsl)+list(ypredl)
        minVr, maxVr = np.min(concatlistR), np.max(concatlistR)
        xrangeR = np.linspace(minVr - minVr*.1, maxVr + maxVr*.1, 2)

        r2ts = r2_score(yobsl, ypredl)
        rmsets = mean_squared_error(yobsl, ypredl, squared=False)
        
        # ax2.set_title('TEST', fontsize=fontsize+4)
        ax2.grid(zorder=1, linestyle=":")
        ax2.scatter(yobsl, ypredl,  s=200)
        ax2.plot(xrangeR, xrangeR, 'r:')

        xtxtR = ax2.get_xticks()[0]
        ytxtR = ax2.get_yticks()[-2]
        
        # plt.plot(np.linspace(0, 1, 10), np.linspace(0, 1, 10), 'r:')
        ax2.set_xlabel('observerd CO2rate [tCO2/h]', fontsize=fontsize_base+2)
        ax2.set_ylabel('predicted CO2rate [tCO2/h]', fontsize=fontsize_base+2)
        ax2.tick_params(axis='both', which='major', labelsize=fontsize_base)
        ax2.text(np.min(xrangeR), np.max(xrangeR), 'N    = %d\nR2   = %.3f \nRMSE = %.3f' % (len(yobsl), r2ts, rmsets), fontsize=fontsize_base-2,va='top', **monofont)
    plt.tight_layout()
    plt.show()

def get_nogo_zone_dict(df):
    """
    automated nogo-zone detection
    """
    vw_list = sorted(list(df.Vw.unique()))[::-1]
    # get min alpha for each wind speed in descending order
    nodo_dict = {vw_: df[df.Vw == vw_].alpha.min() for vw_ in vw_list}
    return nodo_dict


def mask_value_with_nogo(value, wind, alpha, nogo_thresh):
    for idx, (k, v) in enumerate(nogo_thresh.items()):
        if wind >= k and alpha <= v:
            return np.nan
        if idx == len(nogo_thresh) - 1:
            if alpha <= v:
                return np.nan

    if wind == 0:
        return np.nan
    
    return value
    

def motorboat_profile_plot(regressors_dict, plot_df, yVar, ylim=(4, 22)):
    cVar = 'Hs'
    # xVar = 'mu'
    xVar = 'alpha'
    fsize = fontsize_base

    norm_wave  = matplotlib.colors.Normalize(vmin=0, vmax=plot_df.Hs.max())
    # plot_df = plot_df[plot_df.Hs%2 == 0]

    fig, ((ax11, ax12), (ax21, ax22)) = plt.subplots(
        2, 2, figsize=(12, 7), sharex=True#, sharey= (yVar == 'STW') # only STW has comparable values across Load, independent axies for CO2rate
    )

    for ax_idx, ax in enumerate([ax11, ax12, ax21, ax22]):
        unique_loads = get_loads_list(plot_df)
        unique_loads = unique_loads if len(unique_loads) == 4 else [70, 80, 90, 100]
        ld = unique_loads[ax_idx]
        plot_sub_df = plot_df.loc[plot_df.Load == ld]
        cList = plot_sub_df[cVar].astype(int).unique()
        cList = plot_sub_df[cVar].unique()
        cList.sort()
        xDatas, yDatas = plot_sub_df[xVar], plot_sub_df[yVar]
        scatter_points = ax.scatter(xDatas, yDatas, c=plot_sub_df[cVar], cmap=cmap, norm=norm_wave)
        for ic, cval in enumerate(cList):
        # for ic, cval in enumerate(np.arange(1, 10, .5)):
            # chose color
            dftmp = plot_sub_df.loc[plot_sub_df[cVar] == cval, (xVar, yVar)].copy()
            dftmp = dftmp.sort_values(by=[xVar, yVar])


            xData, yData = dftmp[xVar], dftmp[yVar]

            alpha_list = np.linspace(0, 180, 1000)
            

            predictions = [bisplev(alpha, cval, regressors_dict[yVar][ld]) for alpha in alpha_list]
            ax.plot(alpha_list, predictions, c=cmap(norm_wave(cval)), alpha=.7)

            ax.grid(linestyle=":")
            ax.set_xlim(0, 180)
            
            if yVar == 'STW':
                ax.set_ylim(ylim)
            
            ax.set_title(r"$\chi$"+f"={ld}%", pad=8, fontsize=fontsize_base+4)
            ax.tick_params(axis='both', which='major', labelsize=fontsize_base - 2)

        if (ax_idx+1) % 2 == 0:
            # cbar only on right side
            cbar = plt.colorbar(scatter_points, pad=0.01, orientation='vertical', location='right', aspect=40, ax=ax)
            cbar.ax.tick_params(labelsize=fsize)
            cbar.set_label(labels_dict['Hs'], fontsize=fsize+2, labelpad=10)

    # plt.suptitle(ship_id.upper()+(' unige values' if neural_net_dict == 'None' else ' NN'), fontsize=fontsize)
    # ax.legend(loc=(1.05, .8), ncol=2)
    ax11.set_ylabel(labels_dict[yVar], fontsize=fsize+2)
    ax21.set_ylabel(labels_dict[yVar], fontsize=fsize+2)

    ax21.set_xlabel(r'$\delta_a$ [deg]', fontsize=fsize+2)
    ax21.set_xticks(range(0, 181, 30))
    ax21.tick_params(axis='x', which='major', labelsize=fontsize_base - 2)
    ax22.set_xlabel(r'$\delta_a$ [deg]', fontsize=fsize+2)
    ax22.set_xticks(range(0, 181, 30))
    ax22.tick_params(axis='x', which='major', labelsize=fontsize_base - 2)


def sailboat_profile_plot(regressors_dict, plot_df, yVar, ylim=(0, 10)):
    fig, ax = plt.subplots(figsize=(10, 7))
    
    nogo_dict = get_nogo_zone_dict(plot_df)
    
    plt.grid(linestyle=':', zorder=1)
    norm_wind  = matplotlib.colors.Normalize(vmin=0, vmax=plot_df.Vw.max())
    

    scatter_points = ax.scatter(plot_df['alpha'], plot_df[yVar], s=100,
            c=plot_df.Vw, cmap=cmap, norm=norm_wind,
            zorder=6)

    for kts in range(5, 26, 5):
        alpha_list = np.arange(0, 180, .1)
        # spline
        zplt = [mask_value_with_nogo(bisplev(alpha, kts, regressors_dict[yVar]), kts, alpha, nogo_dict) for alpha in alpha_list]
        ax.plot(alpha_list, zplt, zorder=6, c=cmap(norm_wind(kts)), linewidth=1.5)
        # kts-=2

    
    cbar = plt.colorbar(scatter_points, pad=0.01, orientation='vertical', location='right', aspect=40, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize_base+4)
    cbar.set_label(labels_dict['Vw'], fontsize=fontsize_base+6, labelpad=30, rotation=-90)
    ax.set_xticks(range(0, 181, 30))
    ax.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)
    
    # plt.legend(loc='upper center' if 'STW' in yVar else 'upper right', ncol=2)
    plt.ylabel(labels_dict[yVar],fontsize=fontsize_base+6)
    plt.xlabel('$\delta_i$ [deg]',fontsize=fontsize_base+6)
    # plt.title(interp_type+' interp on ' + ship_id)
    # plt.title()
    plt.xlim(0, 180)
    plt.ylim(ylim)


def profile_plot(regressors_dict, vessel_type, plot_df, yVar, ylim=(0, 10)):
    if vessel_type == 'motor':
        motorboat_profile_plot(regressors_dict, plot_df, yVar, ylim=ylim)
    else:
        sailboat_profile_plot(regressors_dict, plot_df, yVar, ylim=ylim)
    plt.show()

def save_dict_as_yaml(data, out_path):
    # Convert the dictionary to YAML
    yaml_data = yaml.dump(data)
    out_path = out_path if out_path.endswith('.yaml') else out_path+'.yaml'
    # Write YAML data to a file (optional)
    with open(f'{out_path}', 'w', encoding='utf-8') as file:
        file.write(yaml_data)

        
def save_LUT_and_namelist(df_LUT, vessel_namelist, LUT_outpath, namelist_outpath):
    df_LUT.to_csv(LUT_outpath, index=False)
    save_dict_as_yaml(vessel_namelist, namelist_outpath)   
        
def save_bspline_files(df, vessel_type, regressors_dict, filename):
    """
        This function saves all the necessary files 
        to use a fitted bpline as a new vessel in VISIR-2.
        
        It saves:
            . the fitted bpline in VISIR-2/Navi/Bspline_models
            . the df representing the LUT in VISIR-2/Navi/LUT
            . the vessel namelist in VISIR-2/_namelist/Navi
    """
    filename_noext = filename.replace('.csv', '')
    # init and create bspline output directory
    bspline_outdir = f'{navi_bspline_path}/extra_{filename_noext}'
    os.makedirs(bspline_outdir, exist_ok=True)
    # init vessel namelist dictionary and its path
    vessel_namelist = {'model':{'type':'motorboat'}}
    namelist_outpath = f'{navi_namelist_path}extra_{filename_noext}.yaml'
    # init LUT output file path
    navi_LUT_outpath = f'{navi_LUT_path}/extra_{filename_noext}.csv'

    if vessel_type == 'motor':
        # for motorboats save one bspline per engine load
        for dep_var in ['STW', 'CO2rate']:
            for ld in get_loads_list(df):
                out_path = f'{bspline_outdir}/{dep_var}_{int(ld)}.bspline'
                with open(out_path, 'wb') as fout:
                    pickle.dump(regressors_dict[dep_var][ld], fout)
            msg = f'{dep_var} BSplines saved in:\n{bspline_outdir}/{dep_var}_*.bspline'
            subblock_print(msg)
        
    else:
        vessel_namelist['model']['type'] = 'sailboat'
        for dep_var in ['STW', 'leeway']:
            out_path = f'{bspline_outdir}/{dep_var}.bspline'
            with open(out_path, 'wb') as fout:
                pickle.dump(regressors_dict[dep_var], fout)
                msg = f'{dep_var} BSpline saved in:\n'+out_path
            subblock_print(msg)#,'\n---------')



    save_LUT_and_namelist(df, vessel_namelist, navi_LUT_outpath, namelist_outpath)
    subblock_print(f'LUT for extra_{filename_noext} saved in:\n{navi_LUT_outpath}')
    subblock_print(f'namelist for extra_{filename_noext} saved in:\n{namelist_outpath}')
