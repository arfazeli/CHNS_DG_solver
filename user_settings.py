"""
Physical and numerical parameters for the CHNS solver.

  Model H  (chns.py)     — uses rho, eta
  Model AGG (chns_agg.py) — uses rho1, rho2, eta1, eta2
"""
import ngsolve as ngs

model = "H" # "H" or "AGG"

# -- phase properties --------------------------------
# φ = +1 → phase 2,  φ = −1 → phase 1
# NOTE: set rho1=rho2 and eta1 = eta2 to use model H
rho1 = 1        # density of phase 1  (kg/m³)
rho2 = 1         # density of phase 2  (kg/m³)
eta1 = 1e-3       # viscosity of phase 1 (Pa·s)
eta2 = 1e-3        # viscosity of phase 2 (Pa·s)

# -- Cahn-Hilliard / interface parameters ----------------------------------
sigma_hat = 0.072   # surface energy density coefficient
eps_ch    = 0.05   # interface thickness parameter
M_mob     = 2.5e-5   # mobility coefficient

# -- Discretisation --------------------------------------------------------
order  = 1   # fes order. the order of pressure is {order - 1}
penalty_param = 10.0    # IP penalty coefficient
eps_p = 1e-8    # pressure stabilization factor
g = 9.81  # gravitational acceleration constant

# -- Adaptive time stepping ------------------------------------------------
dt_init   = 1e-4
dt_min    = 1e-6
dt_max    = 5e-3
local_tol = 1e-4   # tighter for dynamic perturbed-interface run
t_final   = 5

# -- Restart ---------------------------------------------------------------
# If True, skip IC and load the last .sol file from solution/sol/
restart = False

# -- Initial condition selection -------------------------------------------
# "spinodal"            : random cell-average noise (IC 1)
# "block"               : smooth block in lower-left quadrant (IC 2)
# "perturbed_interface" : sinusoidally perturbed horizontal interface (IC 3)
IC_TYPE = "perturbed_interface"

# IC 1 — Spinodal decomposition
IC_SPINODAL_MEAN  = 0.1    # mean composition (bias toward one phase)
IC_SPINODAL_NOISE = 0.05   # amplitude of cell-average random perturbation
IC_SPINODAL_SEED  = 42     # RNG seed for reproducibility

# IC 3 — Perturbed interface
IC_A1 = 0.10   # primary mode amplitude
IC_n1 = 2      # primary mode wavenumber
IC_A2 = 0.06   # secondary mode amplitude
IC_n2 = 4      # secondary mode wavenumber

# -- Mesh (unit square) ----------------------------------------------------
maxh = 0.04        # max mesh element size

# -- Output ----------------------------------------------------------------
save_every = 10 # save the sol every save_every step

# -- Newton solver ---------------------------------------------------------
newton_tol    = 1e-8   # convergence criteria
newton_maxits = 30 # max iter

# -- Parallelism -----------------------------------------------------------
num_threads = 4
