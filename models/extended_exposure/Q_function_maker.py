# importing jax stuff
import jax.numpy as jnp

# function to create the Q function for the extended exposure SEIR model
def Q_fn_maker (N:int, n:int, gamma:float, sigma:jnp.array): 

    # list of inputs:
    # N - number of individuals
    # n - number of E states (equal to S-3)
    # gamma - recovery rate
    # sigma - vector of rates to transition out of E states

    # defining a Q function for the basic SIR model
    def Q_fn (t:int, theta:jnp.array, x_curr:jnp.array):

        # list of inputs:
        # t - current time
        # theta - 1-D array of parameters for the Q matrix (just beta)
        # x_curr - current state of the model at time t-1 (N x S)

        # current number of infected individuals
        num_infected = jnp.sum(x_curr[:,n+1])

        # the Q matrix for one indiviudal
        Q_single = jnp.zeros((n+3,n+3))
        Q_single = Q_single.at[0,1].set(theta[0]*num_infected)
        Q_single = Q_single.at[jnp.arange(1,n+1),jnp.arange(2,n+2)].set(sigma)
        Q_single = Q_single.at[n+1,n+2].set(gamma)

        # calculating the whole Q arrray
        Q = jnp.tile(Q_single, (N, 1, 1))

        # returning the Q array
        return Q
    
    # returning the Q function
    return Q_fn