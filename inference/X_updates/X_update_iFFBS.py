# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom
import jax.lax as jlax

# importing other functions
import iFFBS_fns.forward_filtering as forward_filtering
import iFFBS_fns.backwards_sampling as backwards_sampling
# import inference.X_updates.iFFBS_fns.forward_filtering as forward_filtering
# import inference.X_updates.iFFBS_fns.backwards_sampling as backwards_sampling

# function to create the function to create the function to update X
def update_X_maker_iFFBS_maker(Y_probs_fn):

    # function to create the funciton to update X
    def update_X_maker_iFFBS (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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
            
        # function to run one single latent variable update
        def update_X_single (k_latent:int, A):

            # list of inputs:
            # k_latent - latent variable update counter
            # A - big dictionary
            
            # splitting the key for use in the 6 random number draws
            # key2, subkey1 = jrandom.split(A['key'])
            # key3, subkey2 = jrandom.split(key2)
            # key_new, subkey3 = jrandom.split(key3)
            key_new, subkey1, subkey2, subkey3 = jrandom.split(A['key'], 4)
            A['key'] = key_new

            # randomly choosing an individual to update
            j_update = jrandom.randint(subkey1,(),0,N)

            # making the function for one forward filtering update
            forward_filtering_single = forward_filtering.forward_filtering_single_maker(T, N, S, D, initial_state, Q_fn, j_update, A['X'], A['theta'], Y_probs_fn(A['theta']))

            # starting array for the forward probabilities
            forward_probs = jnp.full((T+1,S),jnp.nan)

            # setting forward probabilites at time 0 -- all are 1 or 0, since initial conditions are constant
            forward_probs = forward_probs.at[0].set(initial_state[j_update])

            # forward filtering (calculating the forward probabilities)
            forward_probs = jlax.fori_loop(1,T+1,forward_filtering_single,forward_probs)
            #forward_probs = jnp.full((T+1,S),1/S)

            # generating the random numbers for the backwards sampling
            U = jrandom.uniform(subkey2,shape=(T-1,))

            # making the function for one backwards sample
            backwards_sampling_single = backwards_sampling.backwards_sampling_single_maker(T, N, S, D, initial_state, Q_fn, j_update, forward_probs, U, A['X'], A['theta'])

            # starting array for the backwards samples
            X_j_prop = jnp.full((T+1,S),jnp.nan)

            # sampling at the final timepoint
            u = jrandom.uniform(subkey3)
            cumsum_final = jnp.cumsum(forward_probs[-1])
            cumsum_final = cumsum_final.at[-1].set(1)
            cumsum_final_0 = jnp.hstack((jnp.zeros((1)),cumsum_final[:-1]))
            X_j_prop_final = (cumsum_final_0 <= u) * (u < cumsum_final)
            X_j_prop = X_j_prop.at[T].set(X_j_prop_final)

            # backwards sampling
            X_j_prop = jlax.fori_loop(0,T-1,backwards_sampling_single,X_j_prop)

            # initial conditions are constant
            X_j_prop = X_j_prop.at[0].set(initial_state[j_update])

            # we always accept the changes
            A['X'] = A['X'].at[:,j_update].set(X_j_prop)
            A['accept_X'] += 1/hyper
            A['adapt']['forward_probs'] = forward_probs

            # returning A
            return A

        # function to update X
        def update_X_inside (A):

            # list of inputs:
            # A - big dictionary

            # updating X, K_latent times
            A = jlax.fori_loop(0,hyper,update_X_single,A)

            # returning A
            return A
        
        # returning the function
        return update_X_inside
    
    # returning the function
    return update_X_maker_iFFBS