import tellurium as te
import jax.numpy as jnp
import jax
from tqdm import tqdm



TMAX = 10*5*60*60
dt = 0.1
n_cell = 500
max_output_rows = 1e9

def simulate_1(tmax):
    mdl = te.loadAntimonyModel("model.ant")
    mdl.setIntegrator("gillespie")
    mdl.integrator.variable_step_size=True
    mdl.integrator.max_output_rows=max_output_rows

    trajectory = mdl.simulate(0, tmax)

    ts, rna1, rna2 = trajectory[:,0], trajectory[:,-2], trajectory[:,-3]
    return trajectory, jnp.array(ts), jnp.array(rna1), jnp.array(rna2)

@jax.jit
def evaluate_piecewise (ts, xs, ys):
    idx = jnp.searchsorted(xs[1:],ts, side="left") #on cherche la position des ts dans xs
    idx = jnp.clip(idx, 0, len(ys)-1)
    return ys[idx]



def main ():
    rna1s, rna2s = [], []
    ts = jnp.linspace(0,TMAX, int(TMAX/dt))
    for _ in tqdm(range(n_cell)):
        _, times_rupture, rna1_rupture, rna2_rupture = simulate_1(TMAX)
        rna1 = evaluate_piecewise(ts, times_rupture, rna1_rupture)
        rna2 = evaluate_piecewise(ts, times_rupture, rna2_rupture)
        rna1s.append(rna1)
        rna2s.append(rna2)
    return rna1s, rna2s
        
