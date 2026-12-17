# finite_Tel
These are examples of scripts used for producing the main results of the paper [Luka Benić et al., *Machine Learning Model for Efficient Nonthermal Tuning of the Charge Density Wave in Monolayer NbSe2*, J. Chem. Theory Comput. 2025, 21, 16, 8130–8141](https://pubs.acs.org/doi/full/10.1021/acs.jctc.5c00959).


## Installation

We have installed *librascal* Python package from [this repository (finite_T_calc branch)](https://github.com/cbenmahm/librascal.git). After the installation you have to change **asemd.py** file with the one we provided in the **python_scripts** directory. Example of the path of the **asemd.py** in the conda environmentm (here named *rascal_calc*):

```bash
~/anaconda3/envs/rascal_calc/lib/python3.9/site-packages/rascal/models/asemd.py
```
For the calculations we have used CPU clusters with both Slurm and PBS workload managers, and a NVIDIA GPU cluster.<br>

Python version used on the CPU clusters is given in the **cpu_python.txt** file and the one on the GPU cluster in the **gpu_python.txt**.

To install conda environments one can use **cpu_environment.yml** and **gpu_environment.yml** files.<br>

For DFT calculations we have used **VASP**, version 6.4.2.


## Usage

**ADJUST ALL OF THE PATHS IN THE SCRIPTS TO YOUR DIRECTORY STRUCTURE!!!**

One can download necessary bigger files: **86_fermi.json**, **86_fermi-krr-weights.npy**, **xdos_0.01_fermi_tot_all.npy** and **ldos_0.01_fermi_tot_all.npy** from [Zenodo](https://zenodo.org/records/15125087).<br>

In the directory **1H_NbSe2_3x3x1** we provide an example of the files used for dataset construction using **VASP**. The given example collects 3x3x1 supercell structures.<br>

After obtaining data from **VASP** we have **OUTCAR** and **vasprun.xml** files (to format **vasprun.xml** files we use commands from the **vasprun_formatting.txt** file from the **bash_scripts** directory) and use the scripts: **wght_nrg_extractor_for_dos.py**, **dos_builder_fermi_align.py**, **concatenation.py** and **mace_sets.py** from the **python_scripts** directory to construct the datasets.<br>

We have trained an machine learning model for the electronic temperature independent part of the free energy using **MACE**. We have performed the training on the NVIDIA GPU cluster using the **sub_1H_NbSe2_mace.sh** script from the **bash_scripts** directory.<br>

To train the model for the electronic density of states at 0K we firstly do the hyperparameter optimization using [Optuna](https://optuna.org/) Python package, which we run using the **1H_NbSe2_DOS_optuna_0.01_fermi.py** script from the **python_scripts** directory. After the hyperparameter optimization we use full training dataset to train the models, using the **full_models.py** script from the **python_scripts** directory.<br>

We perform the harmonic phonon calculations using the **phonons.py** script from the **python_scripts** directory. If we have also performed DFT harmonic phonon calculations with VASP we can plot both of these results using the **plotting_diff_temp_subplots.py** script from the **python_scripts** directory.<br>

To include the anharmonic effects, through the ionic temperatures, when we calculate the phonon dispersions we have used [**SSCHA**](https://sscha.eu/). We have performed the calculations where the electronic temperature is set to 0K and the ionic one changes using the **1H_NbSe2_SSCHA.py** script from the **python_scripts** directory. To perform the calculations with **SSCHA** where we also include electronic temperatures we have used the **1H_NbSe2_laser.py** script from the **python_scripts** directory.<br>

All of the phonon calculations are done with the **c2db-12553.json** unit cell as the starting point.

## How to cite

If you use these scripts, data or models, please cite the paper:

> L. Benić, F. Grasselli, C. Ben Mahmoud, D. Novko, I. Lončarić, *Machine Learning Model for Efficient Nonthermal Tuning of the Charge Density Wave in Monolayer NbSe<sub>2</sub>*, J. Chem. Theory Comput. 21, 8130–8141 (2025), [doi:10.1021/acs.jctc.5c00959](https://doi.org/10.1021/acs.jctc.5c00959).

```bibtex
@article{10.1021/acs.jctc.5c00959,
  author   = {Benić, Luka and Grasselli, Federico and Ben Mahmoud, Chiheb and Novko, Dino and Lončarić, Ivor},
  title    = {Machine Learning Model for Efficient Nonthermal Tuning of the Charge Density Wave in Monolayer NbSe2},
  journal  = {Journal of Chemical Theory and Computation},
  volume   = {21},
  number   = {16},
  pages    = {8130-8141},
  year     = {2025},
  month    = {08},
  abstract = {Understanding and controlling the charge density wave (CDW) phase diagram of transition-metal dichalcogenides are long-studied problems in condensed matter physics. However, due to the complex involvement of electron and lattice degrees of freedom and pronounced anharmonicity, theoretical simulations of the CDW phase diagram at the density-functional-theory level are often numerically demanding. To reduce the computational cost of first-principles modeling by orders of magnitude, we have developed an electronic free-energy machine learning model for monolayer NbSe2 that allows us to control the electronic temperature as a parameter of the model. The ionic temperature is modeled via the stochastic self-consistent harmonic approximation. Our approach relies on a machine learning model of the electronic density of states and zero-temperature interatomic potential. This allows us to explore the CDW phase diagram of monolayer NbSe2 both under thermal and laser-induced nonthermal conditions. Our study provides an accurate estimate of the CDW transition temperature at low cost and can disentangle the role of hot electrons and phonons in the nonthermal ultrafast melting process of the CDW phase in NbSe2.},
  issn     = {1549-9618},
  doi      = {10.1021/acs.jctc.5c00959},
  url      = {https://doi.org/10.1021/acs.jctc.5c00959},
  eprint   = {https://pubs.acs.org/jctcce/article-pdf/21/16/8130/41269152/ct5c00959.pdf}
}
```
