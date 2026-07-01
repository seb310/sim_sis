
import numpy as np

from avg_over_instances_calculator import aggregate_over_instances

sim_ID = "SIsimUNDIRECTED20260517145132"
curves_dir_0 = f"/home/lnf/Desktop/00_sim_SI/{sim_ID}/N100_k2/Curves"

results = aggregate_over_instances(
    curves_dir=curves_dir_0,
    filename_tag=sim_ID,
    tolerance_LCC = 0.1
)

print('n_instances: ',results["n_instances"])


print(results.keys())

print("\n--- CONSISTENCY CHECKS ---")

mean_f = results["mean_fractions"]
var_f = results["var_fractions"]
t = results["time_grid"]

total = mean_f[:, 0] + mean_f[:, 1]

error_mass = np.max(np.abs(total - 1.0))

print("Max |S + I - 1|:", error_mass)

var_S = var_f[:, 0]
var_I = var_f[:, 1]

error_var = np.max(np.abs(var_S - var_I))

print("Max |Var(S) - Var(I)|:", error_var)
