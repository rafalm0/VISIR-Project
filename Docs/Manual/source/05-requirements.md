## 5. Requirements and installation

The only required software to run VISIR-2 is the [Conda](https://anaconda.org/) environment and
package manager.

A single Conda environment file, `visir-venv.yaml`, is included with the source code. It lists all necessary
dependencies for running VISIR-2. 

The initial step involves installing the virtual environment, via:

$`conda env create -f visir-venv.yaml`

Then activate it, in every new console session:

$`conda activate visir-venv`

If you run VISIR-2 from a console, you must ensure that the absolute path to your local
repository copy is added as an environment variable. This can be achieved as follows:

On Unix systems:

$`export PYTHONPATH=$(pwd)`
 or 
$`export PYTHONPATH=/path/to/VISIR-2`

On Windows systems:

$`set PYTHONPATH=%CD%` 
or
$`set PYTHONPATH=C:\path\to\VISIR-2`

To upgrade an existing installation, recreate the environment rather than updating it in place:

$`conda env remove -n visir-venv`

$`conda env create -f visir-venv.yaml`