## 9. Module feature descriptions {#8-suite-s-modules}

VISIR-2 comprises four main modules operating in a cascade (`_a_Grafi`, `_b_Campi`,
`_d_Tracce`, `_e_Visualizzazioni`), interacting with two additional modules (`Navi`, `_c_Pesi`),
as illustrated in Fig.1.

The additional modules are automatically invoked by the primary ones. Advanced users can make
use of the additional modules for further customizations.

The namelists of most modules include an option for performance profiling.

Each module includes a `MAIN_*.py` file where execution initiates and concludes. These modules
log their input conditions into specific `yaml` files, which are stored in the `__product` folder.

Additional details about the VISIR-2 modules are provided in the subsequent subsections. For
more in-depth information, please refer to the reference paper on VISIR-2 ([1] in Sect.12).

### 9.1  _a_Grafi {#8-1-a-grafi}

VISIR-2, like VISIR-1, is based on a graph-search method, making the availability of a graph a
fundamental requirement for running the software. A graph consists of a set of nodes and edges connecting all or (more commonly) a subset of them. The `_a_Grafi` module builds this graph with a node spacing of `invDx` and a connectivity of `nu`, where `nu` defines the maximum number of hops an edge can span. A bathymetric map is utilised to account for the under keel clearance of the vessel. Edges leading to navigation in overly shallow waters
(i.e., with a depth lower than `maxDraught`) are pruned from the graph.
Additionally, the graph domain can be further screened for a minimum offshore distance (set by the `minCoastDistance` key) or for static regions to be avoided during navigation (such as Traffic Separation Schemes, marine protected areas, offshore wind farms or similar, as set by `forbidden_area_polygon` - see Fig.3).

```figure
number: 3
image: images/fig3-forbidden-area.png
alt: Fig.3 - Forbidden area and minimum offshore distance
caption: Spatial domain screening showing available navigation graph nodes (purple dots), constrained by a forbidden area polygon (red) and a `minCoastDistance` of 4nmi
width: 60.6%
```

A console output from  `_a_Grafi` is shown in Fig.4.

```figure
number: 4
image: images/fig4-grafi-console.png
alt: Fig.4 - _a_Grafi console output during execution
caption: _a_Grafi console output during execution.
width: 96.6%
```

### 9.2 _b_Campi {#8-2-b-campi}

The purpose of this module is to perform spatial interpolation of environmental fields to the
graph grid. Users can choose the fields of interest (such as waves, currents, or winds) and
specify the desired spatial interpolation method (either calculating the mean of edge head/tail
field values or using bilinear interpolation at the edge barycentre) through the `Sint` parameter.
The beginning of the console output of `_b_Campi` is shown in Fig.5.

```figure
number: 5
image: images/fig5-campi-console.png
alt: Fig.5 - _b_Campi console output during execution
caption: _b_Campi console output during execution.
width: 97.6%
```


### 9.3  _c_Pesi {#8-3-c-pesi}

This module is responsible for evaluating the edge weights to be subsequently used by the
shortest path algorithms in `_d_Tracce`. These weights include sailing time and CO2 mass flow.
Sailing time depends on both edge length and vessel speed. The latter is determined by the vessel
performance model (provided by the `Navi` module) and the actual environmental conditions. It is
important to note that manual run of `_c_Pesi` is not required, as it is
automatically invoked during the execution of `_d_Tracce.`

### 9.4 _d_Tracce {#8-4-d-tracce}

This module is responsible for calculating the shortest paths, producing routes with the least
length, duration, or CO2 emissions. To utilise this module, users must specify the vessel under
consideration, departure and arrival locations of the route, departure date and time, the
environmental fields to be considered, the designated graph. The departure and arrival locations
can be specified either by geographical coordinates or by international seaport codes. The latter
can be found through a GUI, as shown in Fig.6. It is launched by `MAIN_search_harbours_DB.py`.

```figure
number: 6
image: images/fig6-harbour-gui.png
alt: Fig.6 - harbour-search GUI from MAIN_search_harbours_DB.py
caption: GUI launched by MAIN_search_harbours_DB.py.
width: 97.1%
```

The console output of `_d_Tracce` appears as shown in Fig.7.

```figure
number: 7
image: images/fig7-tracce-console.png
alt: Fig.7 - _d_Tracce console output during execution
caption: _d_Tracce console output during execution.
width: 96.5%
```

This module generates an output file, `Solutions.csv`, containing metrics for the optimal routes,
and other files corresponding to voyage plans in various formats.

The two formats employed by VISIR-2 for storing voyage plans across different routes are selected
based on their complementary features. The XML output facilitates rich metadata and adheres to
strict schema validation, making it suitable for evolving into a standard format for
route exchange. On the other hand, the JSON output, being less verbose, is better suited for
human readability. It serves as a standard format in various environments, including the pandas
library in Python. A JSON-to-RTZ conversion library is also available in the VISIR-2 Zenodo
community[^rtz].

### 9.5 _e_Visualizzazioni {#8-5-e-visualizzazioni}

`_e_Visualizzazioni` is the VISIR-2 module responsible for presenting its results in graphical
formats. It encompasses several common visualisation types: a georeferenced map displaying
optimal tracks and environmental fields, linecharts illustrating the sequence of vessel or sea
values along the tracks, and scatter diagrams offering an overview of key metrics for multiple
tracks in a two-dimensional space with colour coding.

The console output of `_e_Visualizzazioni` may look like as in Fig.8.

```figure
number: 8
image: images/fig8-visualizzazioni-console.png
alt: Fig.8 - _e_Visualizzazioni console output during execution
caption: _e_Visualizzazioni console output during execution.
width: 96.3%
```

Beyond the latest available environmental field timestep, VISIR-2 does not extrapolate, instead holding the field constant (the *persistence hypothesis*). 
Which horizon binds first depends on two independent limits:
- the **forcing horizon**, the last time step present in the input netCDF files;
- the **simulation horizon**, `timeGrid.Ntau` × `timeGrid.Dtau` of the `_d_Tracce` namelist.

A voyage longer than the shorter of the two is thus computed partly on frozen fields. This is
misleading for a long overshoot, so `_e_Visualizzazioni` prints it on the output plots. 


### 9.6  Navi {#8-6-navi}

The namelist within the `Navi` module serves as an interface for selecting the specific vessel
performance model to be employed in the computations of `_c_Pesi` and subsequent modules.

Users have the option to either choose a pre-computed vessel response function from a range of
providers or identify a new response function from an user-provided LUT.

The names of the pre-computed models (i.e., those used also in the [1] reference of this manual)
read either `unige_*` or `unizd_*`.

If a new model is to be identified:

1) Provide a LUT in the form of a `csv` file, with the following (case sensitive) headers:

   1) If sailboat (see Fig.9):
      1) Vw [wind velocity in knots]
      2) alpha [true relative wind angle, corresponds to δi ]
      3) STW [speed through water in knots]
      4) leeway [leeway velocity in knots]
   2) If motorboat:
      1) Hs [significant wave height in metre]
      2) alpha [true relative wave angle, corresponds to δa]
      3) Load [engine load factor in %]
      4) STW [speed through water in knots]
      5) CO2rate [CO2 emission rates in tons per hour]

2) In `Navi/MAIN_vesselModels_identify.py`, specify the following variables

   - `vessel_type`  (either motor or sail)
   - `LUT_base_dir`
   - `filename`
3) Run `Navi/MAIN_vesselModels_identify.py.`

   This generates:
   - `__namelist/Navi/extra_<filename>.yaml`
   - `Navi/Bspline_models/extra_<filename>/*.bspline`
   - `Navi/LUT/extra_<filename>.csv`

```figure
number: 9
image: images/fig9-sailboat-lut.png
alt: Fig.9 - excerpt from a LUT for a sailboat
caption: Excerpt from a LUT for a sailboat
width: 34.2%
```

### 9.7  GUI {#8-7-gui}

The `GUI` module hosts the interactive front-end of VISIR-2. It currently features  harbour selection only.
The entry point is `GUI/MAIN_search_harbours_DB.py`, the interface already shown in Fig.6.

Unlike the pipeline modules, this entry point takes no namelist and no `--job` argument: it is a
launcher. It checks that `PYTHONPATH` is set and that the interface's dependencies (`streamlit`,
`plotly`, `streamlit_plotly_events`) are importable, then starts `GUI/core/HarbourSelection.py` as a
Streamlit app in the browser, from the repository root so that the offline coastline under
`__data/` is found.

In the interface, ports from the port-code database can be picked in two ways: by typing a name
or a code in the search box, which matches either and narrows the list as you type, or by
clicking a marker on the map; clicking a port that is already chosen removes it again. The
selection builds a table of port code, port name, latitude and longitude, which are the values to
be copied into the `_d_Tracce` namelist.