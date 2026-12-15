# Piecewise linear approximation of biochemical dynamics across initial conditions

Claude, 12/5/2026

## Related work

### Piecewise linear models of reaction networks

The closest precedent for your work is a line of research showing that ODE models of chemical and regulatory networks reduce to piecewise linear (PWL) systems in certain parameter limits. It begins with Glass and Kauffman's logical analysis of continuous biochemical control networks ([Glass 1973](https://doi.org/10.1016/0022-5193%2873%2990208-7), not read in full). Kumar and Josić, with Veliz-Cuba, showed that networks with Hill-type or Michaelis–Menten interactions are well tracked by PWL ODEs when the Michaelis–Menten constants are small. The PWL pieces have closed-form solutions and split the state space into nested hypercubes ([Veliz-Cuba 2014](https://doi.org/10.1007/s11538-014-0040-x), not read in full). The gene-regulation community built qualitative simulation on piecewise-affine models ([de Jong 2004](https://doi.org/10.1016/j.bulm.2003.08.010), not read in full) and analysed their equilibria and stability ([Casey 2005](https://doi.org/10.1007/s00285-005-0338-2), not read in full).

### Tropical and dominance-based reduction

For mass-action chemistry, tropicalization replaces each polynomial rate expression with its dominant monomial. On a log scale this gives a piecewise linear (in log-concentration) model whose active pieces change as the trajectory moves through concentration space ([Noel 2012](https://doi.org/10.1016/j.entcs.2012.05.016), not read in full; [Samal 2015](https://doi.org/10.1007/s11538-015-0118-0), not read in full; [Desoeuvres 2022](https://doi.org/10.1007/978-3-031-15034-0_4), not read in full). Beica and colleagues added guaranteed interval bounds, so a tropicalized model's accuracy can be checked rigorously and not just against one simulation ([Beica 2020](https://doi.org/10.1016/j.entcs.2020.06.002), not read in full).

### Hybridization and reachability

Verification researchers approximate nonlinear vector fields with piecewise affine ones on a mesh and propagate a whole *set* of initial states through them, keeping an error term so the result over-approximates the true system ([Asarin 2007](https://doi.org/10.1007/s00236-006-0035-7), not read in full). This has been applied to biological models ([Dang 2011](https://doi.org/10.1016/j.tcs.2011.01.014), not read in full; [Ghosh 2004](https://doi.org/10.1049/sb:20045019), not read in full). This literature is the most direct precedent for asking how a PWL approximation holds over a range of initial conditions.

### Global linearization (Koopman, DMD)

Koopman-operator methods look for one linear model in lifted coordinates that covers many initial conditions at once ([Brunton 2022](https://doi.org/10.1137/21m1401243), not read in full). The standard check there is to fit on some initial conditions and test on held-out ones; Yeung and colleagues did this for a glycolysis model ([Yeung 2019](https://doi.org/10.23919/acc.2019.8815339), not read in full).

## Which initial conditions to vary

The first question is what you are testing. If your PWL fits are over time (breakpoints at times t_k), changing the initial conditions can be evaluated two ways. **Refit**: a fresh PWL fit to each new trajectory, testing whether PWL is still a good description. **Transfer**: the nominal fit's breakpoints and slopes, or a PWL vector field in state space, used to predict the new trajectory, testing whether the approximation generalizes. Time-based breakpoints rarely transfer. State-space (piecewise-affine) approximations are built to transfer, so reporting both is informative.

Changes worth including:

1. **Fold changes on a log scale**: for example 0.1×, 0.5×, 2× and 10× of nominal, one species at a time, then jointly by Latin hypercube or Sobol sampling in log space. Concentrations span orders of magnitude, so linear-scale sampling under-samples the low end.
2. **Crossing thresholds**: initial values that put species on the other side of each Km, Hill threshold or similar constant. PWL validity depends on which regime each rate law is in, so these are where accuracy should break down first.
3. **Conservation laws**: decide whether to move initial conditions *within* a conserved-moiety class (for example free vs bound enzyme with the total fixed) or to change the totals. Changing a total is in effect a parameter change and changes the steady state, so report the two separately.
4. **Zero and steady-state starts**: species that start at zero (products, inducible proteins), and runs that start at the system's steady state and then step one input or species. The second matches most real experiments.
5. **Multistability and separatrices**: if the model has more than one attractor, sample each basin and points near the boundary, where small IC differences lead to very different trajectories and PWL error is likely to be largest.
6. **Physiological ranges**: where measured concentration ranges exist, use them as the outer bounds, so the test reflects real variation rather than arbitrary extremes.

For each run, use an error metric normalized by the trajectory's range, so runs at 10× and 0.1× are comparable, and track a few qualitative features: number of segments, time to peak, final steady state.

## Terminology

There isn't one standard term. The usual ones are **initial-condition sensitivity analysis**, or **global sensitivity analysis** with initial conditions as inputs, sometimes framed as uncertainty propagation through an ODE with random initial conditions ([Weiße 2010](https://doi.org/10.1186/1752-0509-4-144), not read in full; [Zi 2011](https://doi.org/10.1049/iet-syb.2011.0015), not read in full). "Global" is the word that separates finite ranges from infinitesimal (local) changes. In verification, propagating a set of initial states is called **reachability analysis**. In Koopman and machine-learning work, it is called **generalization to (or validation on) held-out initial conditions**. In experimental biology, "perturbation" usually means a finite change (a stimulus, a knockout), so **finite-amplitude perturbation** is also precise and readers will follow it. For your framing, "robustness of the PWL approximation to initial conditions," evaluated by "global sampling of initial conditions," is probably the clearest.

### My Notes on Claude's review
1. Use state-based segmentation.
   1. Could segment by time and then abstract the time based segment to states by finding the centroid of the points in each state.
   2. Can extend the foregoing by also considering the variability of each axis in the state.
   3. Can use Eucledian distance to assess closeness to a state, although may also want to check if the distance between a prediction point and the state lies within the boundaries of the state (as determined by standard deviation of the state definition).
   4. Need to vectorized the calculation of the state for each point in the test_data.
   5. A state based approach addresses issues with oscillating systems since successive oscillations should have the same state.
   6. There may be interesting information in the analysis of state transitions.
   7. May want to merge nearby states. To do this, consider the overlap of their boundaries and set requirements for how much each must overlap the other.
2. Use the term **sensitivity analysis** to describe changes in initial conditions. 