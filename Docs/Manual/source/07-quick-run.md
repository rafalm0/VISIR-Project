## 7. Quick run

Execute following steps.

1. Download the required input data and namelists from  <https://doi.org/10.5281/zenodo.23018319>

2. Expand the zip and install the contents into your VISIR-2 folder

3. Activate the Conda environment and set `PYTHONPATH` to the repository root (Sect.5),
   then run the MAIN_*.py files in each of the modules, i.e.:
   ```
      conda activate visir-venv
      export PYTHONPATH=$(pwd)
      python _a_Grafi/MAIN_Grafi.py
      python _b_Campi/MAIN_Campi.py
      python _d_Tracce/MAIN_Tracce.py
      python _e_Visualizzazioni/MAIN_Visualizzazioni.py
   ```

4. Explore the output in the `__product` folder:
    - Voyageplans
    - Metrics
    - Maps
    - Profile plots