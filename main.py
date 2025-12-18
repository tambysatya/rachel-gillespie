import tellurium as te


def test(tmax):
    mdl = te.loadAntimonyModel("model.ant")
    mdl.setIntegrator("gillespie")
    mdl.integrator.variable_step_size=True

    trajectory = mdl.simulate(0, tmax)

    return trajectory



