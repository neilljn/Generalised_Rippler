# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom

# function to create the observed data
def observation_data_generation_SEIR (N:int, T:int, X:jnp.array, sens:float, spec:float, test_prob:float, key) :

    # list of inputs:
    # N - number of individuals
    # T - number of time steps
    # X - latent variables
    # sens - test sensitivity
    # spec - test specificity
    # test_prob - probability of any individual being test each time step
    # key - jax-like random number key

    # creating an empty matrix of data
    Y = jnp.full((T,N), jnp.nan)

    # looping over all time steps
    for t in range(T):

        # looping over all individuals
        for j in range(N):

            # deciding whether we test or not
            key, subkey = jrandom.split(key)
            test_now = jrandom.binomial(key=subkey,n=1,p=test_prob)
            if test_now == 1:

                # probaility of a positive test
                prob_pos = sens*X[t+1,j,-2] + (1-spec)*(1-X[t+1,j,-2])

                # test result
                key, subkey = jrandom.split(key)
                test_result = jrandom.binomial(key=subkey,n=1,p=prob_pos)
                Y = Y.at[t,j].set(test_result) 

    # returning the data
    return Y