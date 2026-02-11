# importing jax stuff
import jax.numpy as jnp

# function to create the oberservation log likelihood function, given some observed data and latent variables
def log_observation_SEIR_maker (Y:jnp.array, sens:float, spec:float):

    # list of inputs:
    # Y - observation data
    # sens - test sensitivity
    # spec - test specificity

    # creating a log likelihood function based on the latent variables
    def log_observation_SEIR_inside (theta:jnp.array, X:jnp.array):
        
        # the part of the X tensor that concerns the infected state
        X_infected = X[1:,:,-2]

        # find the number of TP/FP/TN/FNs
        test_diff_matrix = Y - X_infected
        TP = jnp.sum((test_diff_matrix==0)*X_infected)
        FN = jnp.sum(test_diff_matrix==-1)
        FP = jnp.sum(test_diff_matrix==1)
        TN = jnp.sum((test_diff_matrix==0)*(1-X_infected))

        # calculating the log likelihood
        ll = (TP*jnp.log(sens)) + (FN*jnp.log(1-sens)) + (TN*jnp.log(spec)) + (FP*jnp.log(1-spec))

        # returning the calculated log likelihood
        return ll

    # returning the function that gives the log likelihood
    return log_observation_SEIR_inside