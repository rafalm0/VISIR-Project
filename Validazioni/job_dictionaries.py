"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

# define job dictionaries
# basic Validazioni pipeline
short_jobNames_msg_dict = {
    'Analytical': {
        'current': {
                        # jobname   ,   message to be printed
            'Grafi' : [('crt_analytic', 'Grafi')],
            'Campi' : [('techy', 'Campi (ETA ~5min)')],
            'Analitiche': [('Techy_curr', 'current analytic')]
        },
        'wave': {
                        # jobname   ,   message to be printed
            'Grafi' : [('wave_analytic', 'Grafi')],
            'Campi' : [('cycloid', 'Campi')],
            'Analitiche': [('cycloid', 'wave analytic')]
        },
    },
    'Numerical': {
        'VISIR1b': {
            'Campi'  : [('campi_MIT', 'Campi')],
            'Pesi'   : [('MIT_test', 'Pesi')],
            'Tracce' : [('MIT_test', 'Tracce')]
        },
        'VISIR2': {
            'Grafi'  : [('Alboran', 'Grafi')],
            'Campi'  : [('alboran_cw', 'Campi')],
            'Pesi'   : [('alboran_cuwi', 'Pesi'), ('alboran_wi', 'Pesi')],
            'Tracce' : [('alboran_cuwi', 'Tracce'), ('alboran_wi', 'Tracce'), ('alboran_cuwiR', 'Tracce'), ('alboran_wiR', 'Tracce')]
        }
    }
}
# full Validazioni pipeline
full_jobNames_msg_dict = {
    'Analytical': {
        'current': {
            # jobname   ,   message to be printed
            'Grafi': [('crt_analytic', 'Grafi'), ('crt_analytic1', 'Grafi'), ('crt_analytic2', 'Grafi'), ('crt_analytic3', 'Grafi')],
            'Campi': [('techy', 'Campi (ETA ~5 min)'), ('techy1', 'Campi (ETA ~40 min)'),
                      # ('techy2', 'Campi (ETA ~1.5 h)'),
                      ('techy3', 'Campi (ETA ~40 min)')],
            'Analitiche': [('Techy_curr', 'current analytic'), ('Techy_curr1', 'current analytic [RAM intensive ~40 GB]'),
                           # ('Techy_curr2', 'current analytic (RAM intensive ~100 GB)'),
                           ('Techy_curr3', 'current analytic [RAM intensive ~50 GB]')]
        },
        'wave': {
            # jobname   ,   message to be printed
            'Grafi': [('wave_analytic', 'Grafi'), ('wave_analytic1', 'Grafi'), ('wave_analytic2', 'Grafi')],
            'Campi': [('cycloid', 'Campi'), ('cycloid1', 'Campi'), ('cycloid2', 'Campi')],
            'Analitiche': [('cycloid', 'wave analytic'), ('cycloid1', 'wave analytic (cycloid)'), ('cycloid2', 'wave analytic')]
        },
    },
    'Numerical': {
        'VISIR1b': {
            'Campi' : [('campi_MIT', 'Campi')] + [(f'campi_MIT{i}', 'Campi') for i in range(1, 8) if i != 5],
            'Pesi' : [('MIT_test', 'Pesi')] +  [(f'MIT_test{i}', 'Pesi') for i in range(1, 8) if i != 5],
            'Tracce' : [('MIT_test', 'Tracce')] +  [(f'MIT_test{i}', 'Tracce') for i in range(1, 8) if i != 5]
        },
        'VISIR2': {
            'Grafi'  : [('Alboran', 'Grafi')] + [(f'Alboran{i}', 'Grafi') for i in range(1, 5)],
            'Campi'  : [('alboran_cw', 'Campi')] + [(f'alboran_cw{i}', 'Campi') for i in range(1, 5)],
            'Pesi'   : [('alboran_cuwi', 'Pesi'), ('alboran_wi', 'Pesi')] +
                       [(f'alboran_cuwi{i}', 'Pesi') for i in range(1, 5)] +
                       [(f'alboran_wi{i}', 'Pesi') for i in range(1, 5)],
            'Tracce' : [('alboran_cuwi', 'Tracce'), ('alboran_wi', 'Tracce')] +
                       [(f'alboran_cuwi{i}', 'Tracce') for i in range(1, 5)] +
                       [(f'alboran_wi{i}', 'Tracce') for i in range(1, 5)] +
                       [('alboran_cuwiR', 'Tracce'), ('alboran_wiR', 'Tracce')] +
                       [(f'alboran_cuwi{i}R', 'Tracce') for i in range(1, 5)] +
                       [(f'alboran_wi{i}R', 'Tracce') for i in range(1, 5)]
        }
    }
}
# zenodo files dictionary
zenodo_files_dict = {
    'Analytical': {
        'current': {
            'short': {
                'url': 'https://zenodo.org/record/8322460/files/',
                'filename': 'current_short.zip',
                'files': ['__namelist/_a_Grafi/crt_analytic.yaml', '__namelist/_b_Campi/techy.yaml', '__namelist/Analitiche/Techy_curr.yaml']
            },
            'full': {
                'url': 'https://zenodo.org/record/8322460/files/',
                'filename': 'current_full.zip',
                'files': ['__namelist/_a_Grafi/crt_analytic.yaml', '__namelist/_b_Campi/techy.yaml', '__namelist/Analitiche/Techy_curr.yaml']+
                        [f'__namelist/_a_Grafi/crt_analytic{i}.yaml' for i in range(1, 4)] +
                        [f'__namelist/_b_Campi/techy{i}.yaml' for i in range(1, 4)] +
                        [f'__namelist/Analitiche/Techy_curr{i}.yaml' for i in range(1, 4)]
            },
        },
        'wave': {
            'short': {
                'url': 'https://zenodo.org/record/8322460/files/',
                'filename': 'wave_short.zip',
                'files': ['__namelist/_a_Grafi/wave_analytic.yaml', '__namelist/_b_Campi/cycloid.yaml', '__namelist/Analitiche/cycloid.yaml']
            },
            'full': {
                'url': 'https://zenodo.org/record/8322460/files/',
                'filename': 'wave_full.zip',
                'files': ['__namelist/_a_Grafi/wave_analytic.yaml', '__namelist/_b_Campi/cycloid.yaml', '__namelist/Analitiche/cycloid.yaml']+
                        [f'__namelist/_a_Grafi/wave_analytic{i}.yaml' for i in range(1, 4)] +
                        [f'__namelist/_b_Campi/cycloid{i}.yaml' for i in range(1, 4)] +
                        [f'__namelist/Analitiche/cycloid{i}.yaml' for i in range(1, 4)]
            },
        }
    },
    'Numerical': {
        'VISIR1b': {
            'short': {
                'url': 'https://zenodo.org/record/8322466/files/',
                'filename': 'zenodo_test_MIT.zip',
                'files': [
                        '__data/envFields/wave/20131226/2013122600_h-HCMR--WAVE-MEDWAM3-MEDATL-b20131226_an00-sv07.00.nc',
                        '__namelist/_a_Grafi/SicilyCanal.yaml', '__namelist/_b_Campi/campi_MIT.yaml',
                        '__namelist/_c_Pesi/MIT_test.yaml', '__namelist/_d_Tracce/MIT_test.yaml', '__product/_a_Grafi/SicilyCanal_nu02_inv047_T03'
                ]
            },
            'full': {
                'url': 'https://zenodo.org/record/8322466/files/',
                'filename': 'zenodo_test_MIT_full.zip',
                'files': ['__data/envFields/wave/20131226/2013122600_h-HCMR--WAVE-MEDWAM3-MEDATL-b20131226_an00-sv07.00.nc']+
                        ['__namelist/_a_Grafi/SicilyCanal.yaml'] + [f'__namelist/_a_Grafi/SicilyCanal{i}.yaml' for i in range(1, 8)] +
                        ['__namelist/_b_Campi/campi_MIT.yaml'] + [f'__namelist/_b_Campi/campi_MIT{i}.yaml' for i in range(1, 8)] +
                        ['__namelist/_c_Pesi/MIT_test.yaml'] + [f'__namelist/_c_Pesi/MIT_test{i}.yaml' for i in range(1, 8)] +
                        ['__namelist/_d_Tracce/MIT_test.yaml'] + [f'__namelist/_d_Tracce/MIT_test{i}.yaml' for i in range(1, 8)] +
                        ['__product/_a_Grafi/SicilyCanal_nu02_inv047_T03', '__product/_a_Grafi/SicilyCanal_nu02_inv094_T03', '__product/_a_Grafi/SicilyCanal_nu02_inv142_T03',
                         '__product/_a_Grafi/SicilyCanal_nu03_inv067_T03', '__product/_a_Grafi/SicilyCanal_nu03_inv134_T03', '__product/_a_Grafi/SicilyCanal_nu04_inv087_T03',
                         '__product/_a_Grafi/SicilyCanal_nu05_inv108_T03', '__product/_a_Grafi/SicilyCanal_nu06_inv129_T03']
            }
        },
        'VISIR2': {
            'short': {
                'url': 'https://zenodo.org/record/10645520/files/',
                'filename': 'zenodo_alboran.zip',
                'files': [
                    '__data/envFields/current/20230607/RTOFS20230607163103216_visir.nc',
                    '__data/envFields/wind/20230607/ECMWF20230607163203219_visir.nc',
                    '__data/bathymetry/alboran_bathy.nc',
                    '__namelist/_a_Grafi/Alboran.yaml', '__namelist/_b_Campi/alboran_cw.yaml',
                    '__namelist/_c_Pesi/alboran_cuwi.yaml', '__namelist/_c_Pesi/alboran_wi.yaml',
                    '__namelist/_d_Tracce/alboran_cuwi.yaml', '__namelist/_d_Tracce/alboran_wi.yaml',
                    '__namelist/_d_Tracce/alboran_cuwiR.yaml', '__namelist/_d_Tracce/alboran_wiR.yaml'
                ]
            },
            'full': {
                'url': 'https://zenodo.org/record/10645520/files/',
                'filename': 'zenodo_alboran_full.zip',
                'files': [
                    '__data/envFields/current/20230607/RTOFS20230607163103216_visir.nc',
                    '__data/envFields/wind/20230607/ECMWF20230607163203219_visir.nc',
                    '__data/bathymetry/alboran_bathy.nc'] +
                    ['__namelist/_a_Grafi/Alboran.yaml'] + [f'__namelist/_a_Grafi/Alboran{i}.yaml' for i in range(1, 5)] +
                    ['__namelist/_b_Campi/alboran_cw.yaml'] + [f'__namelist/_b_Campi/alboran_cw{i}.yaml' for i in range(1, 5)] +
                    ['__namelist/_c_Pesi/alboran_cuwi.yaml', '__namelist/_c_Pesi/alboran_wi.yaml'] +
                    [f'__namelist/_c_Pesi/alboran_cuwi{i}.yaml' for i in range(1, 5)] + [f'__namelist/_c_Pesi/alboran_wi{i}.yaml' for i in range(1, 5)] +
                    ['__namelist/_d_Tracce/alboran_cuwi.yaml', '__namelist/_d_Tracce/alboran_wi.yaml'] +
                    [f'__namelist/_d_Tracce/alboran_cuwi{i}.yaml' for i in range(1, 5)] + [f'__namelist/_d_Tracce/alboran_wi{i}.yaml' for i in range(1, 5)] +
                    ['__namelist/_d_Tracce/alboran_cuwiR.yaml', '__namelist/_d_Tracce/alboran_wiR.yaml'] +
                    [f'__namelist/_d_Tracce/alboran_cuwi{i}R.yaml' for i in range(1, 5)] + [f'__namelist/_d_Tracce/alboran_wi{i}R.yaml' for i in range(1, 5)]
            }
        }
    }
}
#
benchmark_extended_id_dict = {
    'current': 'Current analytic (Techy)',
    'wave'   : 'Wave analytic (cycloid)',
    'VISIR1b': 'VISIR1b (vs. LSE)',
    'VISIR2' : 'VISIR2 (Alboran Sea case study)'
}