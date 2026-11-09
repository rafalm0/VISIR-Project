"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import pandas as pd

from Navi.bspline_identify import *
from Utilita.console_logger import block_print, subblock_print

show_plots = True
show_plots = False

# Specify vessel type (motor, sail)
vessel_type = 'motor'
# vessel_type = 'sail'

# Absolute path of the directory containing the LUT
LUT_base_dir = ''

# filename of the LUT
filename = 'some.csv'

if __name__ == '__main__':

    block_print(f'Starting job for {filename}')

    subblock_print(f'Reading data for {filename}...')
    df = pd.read_csv(f'{LUT_base_dir}/{filename}')

    subblock_print('BSpline fitting...')
    regressors_dict = fit_and_get_bspline(df, vessel_type)

    subblock_print(f'Saving BSpline output files into VISIR-2 folders...')
    save_bspline_files(df, vessel_type, regressors_dict, filename)

    if show_plots:
        plot_pred_obs(regressors_dict, vessel_type, df)
        if vessel_type == 'motor':
            profile_plot(regressors_dict, vessel_type, df, yVar='STW', ylim=(2, 22))
            profile_plot(regressors_dict, vessel_type, df, yVar='CO2rate', ylim=(0, 4))
        else:
            profile_plot(regressors_dict, vessel_type, df, yVar='STW', ylim=(0, 18))
            profile_plot(regressors_dict, vessel_type, df, yVar='leeway', ylim=(0, 1))

    block_print('Done')
