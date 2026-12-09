# State Based Piecewise Linear Approximations

Chemical reaction networks are often modelled as a system of nonlinear differential equations that predict species concentrations over time. The theory for such nonlinear systems is limited in terms of identifying the cause of quantitative behaviors (e.g., settling times, initial transients) and qualitative behaviors (stability, oscillations). For this reason, it is often desirable to create a piecewise linear approximation (**PLA**) to the nonlinear system.

This document describes an approach to constructing PLAs. One approach is to segment the time course so that within each segment a system of linear differential equations provides an accurate approximation of the true trajectory. However, such an approach does not generalize well when considering sensitivity to initial conditions. Thus, instead of constructing predictions based on position in the time course, we focus on the state space. By **state space**, we mean the vector of chemical concentrations at each time point.

## State, Phase Space, and Domains

As noted above, state is the vector of species concentrations. A state trajectory is the sequence of state values observed over a time interval. The subspace in which these are observed is the **phase space** for that time interval.

A **linear phase space domain** (hereafter, just **domain**) is a subspace of the *state space* in which state transitions are accurately approximated by a system of linear differential equations. To construct domains, we assume that there is one or more set of training data (e.g., simulations with different initial conditions).Our approach constructs domains from training data in two steps: (1) use the training data to build piecewise linear fits in time, and (2) transform the time-based segments into state-based domains. This characterization includes: (a) the initial conditions for the domain; (b) its path through state space; and (c) the time increment for each step in the path.

After initial construction, it may be that some domains are nearly coincident with one or more other domain in terms of the state space curve and initial conditions. These domains can be merged.

## Efficient search for nearest neighbor states

We expect to have a very large number of state instances (e.g., $\approx 10^6$) and many thousands of domains for each model. This is due to having (a) many time courses with different initial conditions and (b) a large number of segments in each time course.

In the prediction task, we are given a **current state** and asked to estimate the **next state**. To do this, we need to find a **nearest neighbor state**, hereafter **nn-state**, to the current state. *Nearness* will be evaluated using Eucledean distance on normalized values of state variables (since these can vary by many decimal orders of magnitude).
We use the time position of the nn-state on the curve within the domain and the initial conditions of the domain in which it resides to construct a time based prediction for the next state. Note that there may be more than one nn-state.

How do we efficiently find nn-states? We propose that for each domain there is an enclosing hypercube. So, the first step for locating nn-states is to find which hypercubes include the current state. Note that this can be generalized if necessary so that a single domain is enclosed in multiple hypercubes. One way to construct such a hypercube is by constructing a decision tree.

## Prediction algorithm

At time $t$ with the current state $s_t$, estimate the next state $s_{t+1}$. Let ``S_nn(t)`` be the set of nn-states for $s_t$.

    S_p is empty set (predictions for next state)
    For s in S_nn(t)
        Let D be the domain for s
        Let s0 be the initial conditions for D
        Let t_s be the time at which s occurs in D
        s_next is the domain D linear prediction at time t_next
        Append s_next to S_p
    return median(S_p)

## Critque

### What's sound

The core motivation (lines 3-5) is right: time-indexed segmentation doesn't generalize across initial conditions, so indexing domains by state instead of time is the correct fix if you want one model that works for many trajectories.
Taking the median of multiple nn-based predictions (line 35) is a reasonable robustness move against a single bad neighbor.
Recognizing the scale problem explicitly (line 19, "can vary by many decimal orders of magnitude") is good — many people miss this and get a distance metric dominated by the largest-concentration species.

### Concrete gaps

1. "Normalized" is undefined, and the choice matters a lot (line 19). Z-score, min-max, and log-scale behave very differently for concentration data that spans orders of magnitude and is non-negative. Log-scale is the natural choice for concentrations but breaks at zero/near-zero values, which chemical species routinely hit. This needs to be a stated, justified choice, not an aside — it's load-bearing for every downstream nearest-neighbor result.


2. A domain is really just a discretized curve, not a region — and the doc doesn't own that. Lines 11-13 describe a domain by "its path through state space," and nn-state search (line 22 on) only ever matches against observed training points. So "current state is in domain D" in practice means "current state is near some point on a specific recorded trajectory," not "current state is in some subspace where linearity holds." Two consequences the doc should address but doesn't:

What happens when the current state is far from every hypercube (no nn-state found)? No fallback/extrapolation behavior is specified. For a method whose whole selling point is generalizing to new initial conditions, this is the critical case, not an edge case.
Proximity in raw state space doesn't imply similar local dynamics. Two points can be Euclidean-close while sitting on opposite sides of a separatrix or near a bifurcation, where the Jacobian — and therefore linear validity — differs sharply. Nearest-neighbor-in-state-space is a proxy for "same linear regime," and the doc doesn't justify why it's a good one, or propose a check (e.g., comparing local Jacobians, not just positions).

3. The merge criterion (line 13) is underspecified and possibly wrong. "Nearly coincident... in state space curve and initial conditions" is a geometric criterion. But two domains can be geometrically close while fit by different linear systems (different Jacobians) whose predictions diverge quickly. The project already has machinery for this elsewhere (PiecewiseSystemDiscovery.eliminateChangepoints scores candidate merges by Frobenius-distance-per-accuracy-rate, not just position) — the same validate-by-accuracy idea belongs here: merge only if the merged domain's prediction accuracy stays within tolerance, not just because the curves look alike.


4. The indexing structure doesn't match the stated tool. Line 22 proposes building hypercubes "by constructing a decision tree," but decision trees are a classification/regression tool, and the doc doesn't say what the split criterion or target variable would be — there isn't an obvious one here. What you actually want for "find enclosing regions for nearest-neighbor search" is a spatial index (KD-tree, ball-tree, R-tree, or an LSH scheme for higher dimensions), which is also a much more standard, off-the-shelf solution. Worth noting too: with ~10^6 points and "thousands" of domains, this is a modest-sized problem for off-the-shelf tools (e.g. scikit-learn's BallTree) — the bespoke hypercube scheme may be solving a scaling problem that doesn't actually exist at this size, unless the real driver is dimensionality (next point) rather than point count.


5. Dimensionality isn't discussed at all. State-space dimension = number of species, which can be large. Euclidean nearest-neighbor search degrades badly as dimension grows (curse of dimensionality) — distances start to concentrate and "nearest" stops being meaningfully different from "far." This is probably the single biggest risk to the whole approach and the doc doesn't mention it. Worth connecting to the existing README guidance (already honored elsewhere in this codebase) to exclude boundary species — restricting to the smallest sufficient set of dynamic species would help here too.


6. The prediction algorithm (lines 24-35) has a gap: t_next is used but never defined. Only t_s (the nn-state's time within its domain) is computed; t_next presumably should be t_s + Δt where Δt is the global step from t to t+1 — but that assumes the domain's internal clock advances at the same rate as whatever external clock drives s_t, which is exactly the kind of assumption the whole state-based approach was introduced to avoid (line 5: sensitivity to initial conditions implies trajectories don't share a single time axis). This should be made explicit and justified, not left implicit.


7. median(S_p) (line 35) is likely the wrong aggregator as stated. Applied coordinate-wise to vectors, the median doesn't correspond to any real state and isn't rotation-invariant; it also treats a neighbor at distance 0.01 the same as one at distance 10. An inverse-distance-weighted average (or geometric median, if outlier robustness is really the goal) would better reflect that nearer neighbors should dominate the prediction.


8. No accuracy/success criterion is tied back to domain construction. The doc never says how "accurate approximation" (line 3's stated goal) is measured for the resulting piecewise model, or how that compares to the existing time-based PiecewiseSystemDiscovery already in this repo. Given the added complexity (hypercube indexing, state-space merging, nn-state search), it's worth stating up front what accuracy/complexity tradeoff would justify building this versus just running the existing time-based approach per-initial-condition.


Bottom line: the state-vs-time framing is the right call, but the doc currently describes intent without the design decisions that determine whether it actually works — the distance metric, the no-match fallback, the index structure, and the aggregation rule are all left open, and at least one of them (dimensionality) could be a go/no-go issue rather than a detail.