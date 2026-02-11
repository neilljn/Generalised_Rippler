# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom

# function to make the function for the U update
def prop_U_maker (T:int, N:int, hyper):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # hyper - tuple of hyperparameters

    # function to alter the matrix of random numbers (in jax)
    def prop_U (U:jnp.array, U_low:jnp.array, U_upp:jnp.array, indiv_noncentred:jnp.array, subkey2, subkey3, subkey4, subkey5):

        # list of inputs:
        # U - current matrix of random numbers
        # U_low - matrix of the lower bounds that could produce the current latent variables
        # U_upp - matrix of the upper bounds that could produce the current latent variables
        # indiv_noncentred - individuals who are to be non-centred
        # subkey2, subkey3, subkey4, subkey5 - jax-style key for random numbers
        
        # choosing which element of U to change
        U_widths = 1 + U_low[:,indiv_noncentred] - U_upp[:,indiv_noncentred]
        U_widths_vector = jnp.reshape(U_widths,hyper[1]*T)
        U_widths_vector_cumsum = jnp.cumsum(U_widths_vector)
        sum_U_widths = U_widths_vector_cumsum[-1]
        u_element = jrandom.uniform(key=subkey2, minval=0, maxval=sum_U_widths)
        index = jnp.sum(U_widths_vector_cumsum < u_element)
        j_within_noncentred = index % hyper[1]
        i = (index - j_within_noncentred) // hyper[1]
        j = indiv_noncentred[j_within_noncentred]

        # calculating the probability of decreasing the chosen element
        p_decrease = U_low[i,j] / (1 - U_upp[i,j] + U_low[i,j])

        # sampling whether the new value will be below the lower bound
        a_low = jrandom.binomial(key=subkey3, n=1, p=p_decrease)

        # sampling between 0 and the lower bound, and between the upper bound and 1
        v_low = jrandom.uniform(key=subkey4, minval=0, maxval=U_low[i,j])
        v_upp = jrandom.uniform(key=subkey5, minval=U_upp[i,j], maxval=1)

        # determing the new value of the changed element
        u_new = a_low*v_low + (1-a_low)*v_upp

        # chaning the selected element of U_prop
        U_prop = U.at[i,j].set(u_new)

        # returning proposed random number matrix
        return U_prop

    # returning the function
    return prop_U