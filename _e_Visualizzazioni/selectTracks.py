"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""




def filterSolutions(solutions, filters):

    if len(filters.chi_values) > 0:
        powers = []
        for load in filters.chi_values:
            powers = powers + [nearestValue(solutions, 'Power', load)]
        if set(filters.chi_values) - set(powers):
            print('Selected engine load not found - considering nearest values instead')
        solutions = solutions[solutions['Power'].isin(powers)]

    # if filters.delays:
    #     delays = []
    #     for delay in filters.loads:
    #         delays = delays + [nearestValue(solutions, 'Delay', delay)]
    #     if set(filters.delays) - set(delays):
    #         print('Selected delays not found - considering nearest values instead')
    #     solutions = solutions[solutions['Delay'].isin(delays)]

    filters.optimPars = [filters.optimPars] if isinstance(filters.optimPars, str) and len(filters.optimPars) > 0 else filters.optimPars

    if len(filters.optimPars) > 0:
        oprim_var = [x for x in solutions.columns if 'type' in x.lower()][0]
        if set(filters.optimPars) - set(solutions[oprim_var]):
            print('Selected optimal objectives not found - considering only available ones')
        else:
            solutions = solutions[solutions[oprim_var].isin(filters.optimPars)]

    return solutions


def nearestValue(df, column, target):
    values = df[column].unique()
    return min(values, key=lambda x: abs(x-target))
