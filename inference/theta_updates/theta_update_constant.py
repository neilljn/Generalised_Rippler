# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom

# function to create the funciton to update theta
def update_theta_maker_constant (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # D - number of parameters
    # initial_state - initial conditions of the latent
    # ll_Y - function of log likelihood of observed data (theta, X -> float)
    # ll_X - function of the log likelihood of the transmission model given the parameters (theta, X -> float)
    # l_prior_theta - function of the log of the prior distribution of theta (theta -> float)
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    # hyper - dict of hyperparameters for use in the theta and X updates

    # function to update theta
    def update_theta_inside (A):
        
        # list of inputs:
        # A - big dictionary

        # make no change apart from accepting
        A['accept_theta'] += 1

        # returning A
        return A
    
    # returning the function
    return update_theta_inside