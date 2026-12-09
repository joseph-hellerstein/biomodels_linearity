# State Based Piecewise Linear Approximation

This document describes an approach to constructing piecewise linear approximations based on the state of the chemical network, not just time. The motivation is that a time-based approach is unlikely to be fairly sensitive to changes in initial conditions.

## State, Phase Space, and Domains

Our state is the vector of species concentrations. The plot of state transitions overtime constitutes the phase space. Most texts focus on a phase space of dimension one or two because of difficulties in visualization. Here, we consider higher dimensional states in the 10s or more. One way to visualize this higher dimensional space is using radar plots for points in the space.

A **linear phase space domain** (hereafter, just **domain**) is a subspace of the state space (the set of all state values) in which state transitions can be approximated well by a system of linear differential equations. One way to construct a domain is to do a piecewise linear fit in time, and then characterize the subset of state space for each time segment. Our characterization is the path through state space for the segment. In our work, a domain is specified by: (a) its initial conditions; (b) its path through state space; and (c) the time increment for each step in the path.

## Efficient search for nearest neighbor states

We expect to have a very large number of state instances (e.g., $\approx 10^6$) and many thousands of domains for each model. This is due to having (a) many time courses with different initial conditions and (b) a large number of segments in each time course.

In the prediction task, we are given a current state instance, hereafter **current state**, and asked to estimate the **next state**. To do this, we need to find one or more **nearest neighbor state instance**, hereafter **nn-state**, to the current state.
We use the time position of the nn-state and the initial conditions of the domain in which it resides to construct a time based prediction for the next state.

How do we efficiently find nn-states? We propose that for each domain there is an enclosing hypercube. So, the first step for locating nn-states is to find which hypercubes include the current state. Note that this can be generalized if necessary so that a single domain is enclosed in multiple hypercubes. One way to construct such a hypercube is by constructing a decision tree.

## Prediction algorithm

At time $t$ with the current state $s_t$, estimate the next state $s_{t+1}$.

    Let S_nn is the set of all nn-states
    S_p is empty set (predictions for next state)
    For s_t in S_nn
        Let D be the domain for s
        Let s0 be the initial conditions for D
        Let t_s be the time at which s occurs in D
        s_next is the D linear prediction at time t_next
        Append s_next to S_p
    return median(S_p)
