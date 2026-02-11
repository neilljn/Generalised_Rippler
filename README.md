# Generalised Rippler

Contains code used for the paper 'Non-centred Bayesian inference for discrete-valued state-transition models: the Rippler algorithm', currently on arXiv: _link TBA_.

The _inference_ folder contains a functions to perform Bayesian inference on individual-based discrete-time stochastic epidemic models (or any coupled hidden Markov model), including the Rippler method, the data-informed Rippler method, and the individual forward-filtering backwards-sampling algorithm. The _models_ folder contains simulation studies using the each of the three methods mentioned above. The _simulation_ file contains a function for simulating transmission for an individual-based discrete-time stochastic epidemic model.

The Python code requires the following packages to run: numpy, jax, matplotlib, time.
