# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom

# function to create the funciton to update theta
def update_theta_maker (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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

    # defining the scale function
    def scale (k:int):
        return 1 - 1.01**-(k+200)

    # function to update theta
    def update_theta_inside (A):
        
        # splitting the key
        key2, subkey1 = jrandom.split(A['key'])
        key_new, subkey2 = jrandom.split(key2)
        A['key'] = key_new

        # proposing a new theta
        # theta_prop = jnp.array([theta[0] + A['adapt']['lambda']*jrandom.normal(key=subkey1)])
        theta_prop = A['theta'] + A['adapt']['lambda']*jrandom.normal(key=subkey1)

        # probability of accepting the move
        log_accept_prob = ll_Y(theta_prop,A['X']) + ll_X(theta_prop,A['X']) + l_prior_theta(theta_prop) - ll_Y(A['theta'],A['X']) - ll_X(A['theta'],A['X']) - l_prior_theta(A['theta'])
        
        # accepting the move or not
        u = jrandom.uniform(key=subkey2)
        accept = (jnp.log(u) < log_accept_prob)

        # making any needed changes
        A['theta'] = accept*theta_prop + (1-accept)*A['theta']
        A['accept_theta'] += accept
        A['adapt']['lambda'] = accept*A['adapt']['lambda']*(scale(A['k'])**-2) + (1-accept)*A['adapt']['lambda']*scale(A['k'])

        # return changes
        return A
    
    # returning the function
    return update_theta_inside