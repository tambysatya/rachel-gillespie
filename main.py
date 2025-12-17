import tellurium as te


def test(tmax, n_steps):
    mdl = te.loadAntimonyModel("model.ant")
    mdl.setIntegrator("gillespie")
    mdl.integrator.variable_step_size=True

    trajectory = mdl.simulate(0, tmax, n_steps)

    return trajectory



