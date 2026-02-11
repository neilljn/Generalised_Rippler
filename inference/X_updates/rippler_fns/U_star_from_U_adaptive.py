# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom

# function to make the function for the U update
def prop_U_maker (T:int, N:int, K_U_max:int):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # K_U_max - maximium number of U elements to change

    # function to alter the matrix of random numbers (in jax)
    def prop_U (U:jnp.array, U_low:jnp.array, U_upp:jnp.array, K_U:float, subkey4, subkey5, subkey6, subkey7):

        # list of inputs:
        # U - current matrix of random numbers
        # U_low - matrix of the lower bounds that could produce the current latent variables
        # U_upp - matrix of the upper bounds that could produce the current latent variables
        # K_U - current number of U elements to change
        # subkey4, subkey5, subkey6, subkey7 - jax-style key for random numbers
        
        # choosing which element of U to change
        U_widths = 1 + U_low - U_upp
        U_widths_vector = jnp.reshape(U_widths,N*T)
        U_widths_vector_cumsum = jnp.cumsum(U_widths_vector)
        sum_U_widths = U_widths_vector_cumsum[-1]
        u_element = jrandom.uniform(key=subkey4, minval=0, maxval=sum_U_widths, shape=(K_U_max,))
        index = jnp.sum(jnp.tile(U_widths_vector_cumsum, (K_U_max,1)) < jnp.transpose(jnp.tile(u_element, (N*T,1))), axis=1)
        j = index % N
        i = (index - j) // N

        # calculating the probability of decreasing the chosen element
        p_decrease = U_low[i,j] / (1 - U_upp[i,j] + U_low[i,j])

        # sampling whether the new value will be below the lower bound
        a_low = jrandom.binomial(key=subkey5, n=1, p=p_decrease, shape=(K_U_max,))

        # sampling between 0 and the lower bound, and between the upper bound and 1
        v_low = jrandom.uniform(key=subkey6, minval=0, maxval=U_low[i,j], shape=(K_U_max,))
        v_upp = jrandom.uniform(key=subkey7, minval=U_upp[i,j], maxval=1, shape=(K_U_max,))

        # determing the new value of the changed element
        u_new_max = a_low*v_low + (1-a_low)*v_upp

        # modifing based on K_U
        u_current = U[i,j]
        too_big = (jnp.arange(1,K_U_max+1)>K_U)
        too_big = jnp.flip(too_big)
        u_new = u_new_max*(1-too_big) + u_current*too_big

        # chaning the selected element of U_prop
        U_prop = U.at[i,j].set(u_new)

        # returning proposed random number matrix
        return U_prop

    # returning the function
    return prop_U