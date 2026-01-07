import tellurium as te
import jax.numpy as jnp
import jax
from tqdm import tqdm



TMAX = 10*5*60*60
dt = 10
n_cell = 500
max_output_rows = 1e9
TRUNCATE_FROM=2000

gpu = jax.devices('gpu')[0]
cpu = jax.devices('cpu')[0]

def simulate_1(params, tmax):
    mdl = te.loadAntimonyModel("model.ant")
    mdl.setIntegrator("gillespie")
    mdl.integrator.variable_step_size=True
    mdl.integrator.max_output_rows=max_output_rows

    for k, v in params.items():
        setattr(mdl, k, v)

    trajectory = mdl.simulate(0, tmax)

    ts, rna1, rna2 = trajectory[:,0], trajectory[:,-2], trajectory[:,-3]
    ts, rna1, rna2 =  jnp.array(ts, device=cpu), jnp.array(rna1, device=cpu), jnp.array(rna2, device=cpu)
    return ts, rna1, rna2


@jax.jit
def evaluate_piecewise (ts, xs, ys):
    idx = jnp.searchsorted(xs[1:],ts, side="left") #on cherche la position des ts dans xs
    idx = jnp.clip(idx, 0, len(ys)-1)
    return ys[idx]


def simulate_n(params, tmax, n_cell):
    print (f"Simulating {n_cell} cells")
    ts, rna1s, rna2s = [],[],[]
    for _ in tqdm(range(n_cell)):
        times, rna1, rna2 = simulate_1(params, tmax)
        ts.append(times), rna1s.append(rna1), rna2s.append(rna2)
    return ts, rna1s, rna2s


def add_padding (x, max_size, value):
    ret = jnp.full(max_size, value)
    return ret.at[:len(x)].set(x)

def mk_chunks (mat, chunk_size):
    max_size = len(mat)
    ret = []
    for start in range(0, max_size, chunk_size):
        end = min(start+chunk_size, max_size)
        ret.append(mat[start:end])
    return jnp.stack(ret)



@jax.jit
def evaluate_list_piecewise (rupt_times, rupt_rna1s, rupt_rna2s):
    ts = jnp.linspace(0,TMAX, int(TMAX/dt))
    times, rna1s, rna2s = [],[],[]
    print ("evaluating")
    for t, rna1, rna2 in tqdm(zip(rupt_times, rupt_rna1s, rupt_rna2s)):
        t_gpu = jax.device_put(t, device=gpu)
        rna1_gpu = jax.device_put(rna1, device=gpu)
        rna2_gpu = jax.device_put(rna2, device=gpu)
        rna1_v = evaluate_piecewise(ts, t_gpu, rna1_gpu)
        rna2_v = evaluate_piecewise(ts, t_gpu, rna2_gpu)

        rna1s.append(rna1_v)
        rna2s.append(rna2_v)


    rna1s, rna2s = jnp.stack(rna1s), jnp.stack(rna2s)
    return rna1s, rna2s



def getSignal (params, n_cell=n_cell, tmax=TMAX):
    rupt_times, rupt_rna1s, rupt_rna2s = simulate_n(params, tmax, n_cell)
    max_times_len = max ([t.size for t in rupt_times])
    
    #rna1s, rna2s = [], []
    #ts = jnp.linspace(0,TMAX, int(TMAX/dt))
    #print ("evaluating")
    #for time, rna1, rna2 in tqdm(zip(rupt_times, rupt_rna1s, rupt_rna2s)):
    #    rna1s.append(evaluate_piecewise(ts,time, rna1))
    #    rna2s.append(evaluate_piecewise(ts,time, rna2))
    
    rna1s, rna2s = evaluate_list_piecewise(rupt_times, rupt_rna1s, rupt_rna2s)

   # ret_rna1s, ret_rna2s = [], []
   # times, rna1s, rna2s = mk_chunks(times, chunk_size), mk_chunks(rna1s, chunk_size), mk_chunks(rna2s, chunk_size)
   # for t, rna1, rna2 in zip(times, rna1s, rna2s):
   #     ret_rna1s.append(evaluate_batched(ts, t, rna1))
   #     ret_rna2s.append(evaluate_batched(ts, t, rna2))
   # return ret_rna1s, ret_rna2s

#
    return rna1s, rna2s



def readLine (l):
    w = l.split(",")
    k0p,k0m,km,f,h,kini,mu,Ce,Cmu,fph = [float(x) for x in w]
    params = {"k0p":k0p, "k0m":k0m, "km":km, "f":f, "h":h, "kini":kini, "mu":mu}
    tmax = 50*(1/f+1/h) 
    return params, tmax

def main (n=0):
    with open("params.csv", "r") as file:
        for i,l in enumerate(file):
            if i == 0 or i < n:
                continue
            print ("Processing row ", i)
            params, tmax = readLine(l)
            rna1s, rna2s = getSignal (params, n_cell, tmax)

            #Truncating
            rna1s = rna1s[:,TRUNCATE_FROM:]
            rna2s = rna2s[:,TRUNCATE_FROM:]

            #Centering
            rna1s = (rna1s.T - rna1s.mean(axis=1).T).T
            rna2s = (rna2s.T - rna2s.mean(axis=1).T).T
            crosscorr = crossCorrelation(rna1s, rna2s)

            jnp.save(f"results/{i}.npy", crosscorr)




def readFile ():
    with open("params.csv", "r") as file:
        min_val, best_l = 100, 0
        for i,l in enumerate(file):
            if i == 0:
                continue

            val = float(l.split(",")[-1])
            if val < min_val:
                best_l = l
        return best_l


@jax.jit
def crossCorrelation(rna1, rna2):
    n = rna1.shape
    crosscorr = jnp.mean(
        jnp.fft.ifft(
            jnp.conj(jnp.fft.fft(rna1, axis=1)) *
            jnp.fft.fft(rna2, axis=1),
            axis=1
        ),
        axis=0
    ) / n[1]  
    return crosscorr
