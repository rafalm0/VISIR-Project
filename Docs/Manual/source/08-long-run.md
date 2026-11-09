## 8. Detailed Run Information

For VISIR-2 runs in customized regions and using own environmental and vessel information, do the following:   

1. To download the required input data, your approach will depend on whether you want a) to reproduce the results of paper [1] or b) run the model with a new configuration. Here is how you can do it:

   For a) download data from <https://doi.org/10.5281/zenodo.10674079>

   For b) download:

   - bathymetry (recommended source: [GEBCO](https://www.gebco.net/), 2D netcdf for user-defined areas)
   - marine fields: with waves as a minimum (recommended choice: [Copernicus Marine Service](https://marine.copernicus.eu/) fields)
   - Shoreline (e.g. from [Natural Earth](https://www.naturalearthdata.com/)[^shoreline]) used just for visualisation purposes

2. Execute:

   i) Duplicate the template file located in the `__namelist/_a_Grafi` subfolder  (both `.yaml` and`.yml` file formats are supported). Each namelist includes inline documentation of the meaning and available options for each key.    Note: the original `template_*.yaml` files in the `__namelist` subfolders must be left untouched and the filename must not include the `template` string.

   ii)  Fill the duplicated namelist file by following the provided inline instructions. Note: all valued variables in the template must be also filled in its copy.

   iii) Run  `MAIN_Grafi.py`

3. As step 2 but for `_b_Campi`

   Note: It is recommended to use a single file containing all time steps of the environmental field of interest, rather than separate files for each time step. Please refer to `_b_Campi/readEnvFields.py` (`get_readNetCDF` function) for guidance.
4. Do not manually run `_c_Pesi`. Rather, do as step 2 but for `_d_Tracce.` If dealing with harbour codes[^harbours] in the corresponding namelist, launching `MAIN_search_harbours_DB.py` in the `GUI` module is recommended.
5. As step 2 but for `_e_Visualizzazioni`
6. Explore the output:
    - Voyageplans
    - Metrics
    - Maps
    - Profile plots

Non-interactive runs: every MAIN_*.py accepts a --job/-j \<namelist\> argument, so the
steps above can be scripted without the interactive job picker. For example:
```
python _a_Grafi/MAIN_Grafi.py --job Tyrrhenian
python _d_Tracce/MAIN_Tracce.py --job alboran_cuwi
```

Omitting the flag falls back to the legacy interactive picker. Pass -h to any of them for its
argument summary.


The `Navi` and `GUI` modules are driven differently: `MAIN_vesselModels_identify.py` reads the
variables set at the top of the script itself, and `MAIN_search_harbours_DB.py` simply opens the
harbour-search interface.

Note that two launching modes are available (demonstrated below using the `_a_Grafi` module):

* **Interactive mode** (launches a namelist picker interface):
  ```
  python _a_Grafi/MAIN_Grafi.py
  ```
* **Direct submission** (specifies a parameter file directly):
  ```
  python _a_Grafi/MAIN_Grafi.py --job <namelist>
  ```

To inspect supported arguments:
   ```
   python _a_Grafi/MAIN_Grafi.py -h
   ```