## 6. Suite overall structure

The principal modules in the VISIR-2 workflow are:

`_a_Grafi`, `_b_Campi`, `_d_Tracce`, `_e_Visualizzazioni`

The graph grids are created in _a_Grafi, the environmental fields are preprocessed in _b_Campi and then used for graph weight computation. They flow into _d_Tracce for the computation of the optimal ship paths, with _e_Visualizzazioni rendering the results.

```figure
number: 1
image: images/fig1-module-structure.png
alt: Fig.1 - The VISIR-2 workflow
caption: The VISIR-2 workflow. The blocks with the thicker frame must be run by the end-user. The other blocks should be edited for an advanced use of VISIR-2. The wavy arrow indicates the code flow.
width: 82.2%
```

In the installation folder, you will notice the presence of three directories (Fig.2):

`__data, __namelist, __product`

```figure
number: 2
image: images/fig2-suite-folders.png
alt: Fig.2 - three relevant folders within the VISIR-2 suite
caption: Three relevant folders within the VISIR-2 suite.
width: 22.2%
```

The first directory contains raw environmental data and a port code database, the second one
includes namelists required to execute each VISIR-2 module, and the third one holds the outcomes
of VISIR-2 processing. Additionally, the `__product` folder contains a copy of the actual
namelists used for execution.

Both the `__namelist` and `__product` folders are organised into subfolders named after the main
VISIR-2 modules.

Note that `_c_Pesi` has its own namelist even though it is never run directly: it is
automatically invoked by `_d_Tracce`.

Each of the `__namelist` subfolders, except `Analitiche`, contains a `template_*.yaml` file. It provides a guidance for the actual namelists to be filled by the user. 

The core VISIR-2 outputs are located in `__product/_d_Tracce/<run_folder>/` and are:

- `Solutions.*`         : a table of key metrics for the selected routes
- `*_voyageplan.*:` set of files detailing the sequence of route waypoints, ship kinematics, and corresponding environmental information. A file exists for each optimization objective. The voyage plans are saved in both `xml` and `json` format.

Additionally, there are supplementary VISIR-2 modules:

<p><code>Navi</code>, <code>GUI</code>, <code>Utilita</code>, <code>Validazioni</code></p>