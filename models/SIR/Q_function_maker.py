# importing jax stuff
import jax.numpy as jnp

# function to create the Q function for the basic SIR model
def Q_fn_maker (N:int, gamma:float): 

    # list of inputs:
    # N - number of individuals
    # gamma - recovery rate

    # defining a Q function for the basic SIR model
    def Q_fn (t:int, theta:jnp.array, x_curr:jnp.array):

        # list of inputs:
        # t - current time
        # x_curr - current state of the model at time t-1 (N x S)
        # theta - 1-D array of parameters for the Q matrix (just beta)

        # current number of infected individuals
        num_infected = jnp.sum(x_curr[:,1])

        # the Q matrix for one indiviudal
        Q_single = jnp.array([[0,theta[0]*num_infected,0],[0,0,gamma],[0,0,0]])

        # calculating the whole Q arrray
        Q = jnp.tile(Q_single, (N, 1, 1))

        # returning the Q array
        return Q
    
    # returning the Q function
    return Q_fn