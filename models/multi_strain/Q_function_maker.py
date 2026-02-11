# importing jax stuff
import jax.numpy as jnp

# function to create the Q function for the basic multi strain SIS model
def Q_fn_maker (N:int, n:int, gamma:jnp.array, alpha:jnp.array, delta:float): 

    # list of inputs:
    # N - number of individuals
    # n - number of I states (equal to S-1)
    # gamma - vector of recovery rates for each strain
    # alpha - vector of external infection rates for each strain
    # delta - competition discount

    # defining a Q function for the basic SIR model
    def Q_fn (t:int, theta:jnp.array, x_curr:jnp.array):

        # list of inputs:
        # t - current time
        # theta - 1-D array of parameters for the Q matrix (beta for each strain)
        # x_curr - current state of the model at time t-1 (N x S)

        # current number of infected individuals for each strain
        num_infected_strain = jnp.sum(x_curr[:,1:],axis=0)

        # calculating the infection rate for each strain
        infection_rate_strain = alpha + theta*num_infected_strain

        # the Q matrix for one indiviudal
        Q_single = jnp.zeros((n+1,n+1))
        Q_single = Q_single.at[1:,0].set(gamma)
        Q_single = Q_single.at[0,1:].set(infection_rate_strain)
        Q_single = Q_single.at[1:,1:].set(jnp.tile(delta*infection_rate_strain,(n,1)))
        Q_single = jnp.fill_diagonal(Q_single,0,inplace=False)

        # calculating the whole Q arrray
        Q = jnp.tile(Q_single, (N, 1, 1))

        # returning the Q array
        return Q
    
    # returning the Q function
    return Q_fn