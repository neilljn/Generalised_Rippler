# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom
import jax.lax as jlax

# importing other functions
import rippler_fns.U_bounds_hybrid as U_bounds_hybrid
import rippler_fns.X_star_from_U_star_hybrid as X_star_from_U_star_hybrid

# function to create the function to create the function to update X
def update_X_maker_rippler_hybrid_alt_maker(Y_probs_fn):

    # function to create the funciton to update X
    def update_X_maker_rippler_hybrid_alt (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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
        # hyper - dict of hyperparameters for use in the theta and X updates (K_latent, K_U)

        # making the functions
        U_bounds_prop = U_bounds_hybrid.U_bounds_maker(T, N, S, Q_fn, Y_probs_fn)
        X_from_U = X_star_from_U_star_hybrid.X_from_U_maker(T, N, S, D, initial_state, Q_fn, Y_probs_fn)
            
        # function to run one single latent variable update
        def update_X_single (k_latent:int, A):

            # list of inputs:
            # k_latent - latent variable update counter
            # A - big dictionary
            
            # splitting the key for use in the 6 random number draws
            # key2, subkey1 = jrandom.split(A['key'])
            # key_new, subkey2 = jrandom.split(key2)
            key_new, subkey1, subkey2 = jrandom.split(A['key'],3)
            A['key'] = key_new

            # proposing a new random number matrix U_prop
            U_prop = jrandom.uniform(key=subkey1, shape=(T,N))

            # from U_prop we find X_prop, U_low_prop, U_upp_prop
            X_prop, U_low_prop, U_upp_prop, log_q_prop = X_from_U (U_prop, A['theta'])

            # calculating the probability of accepting the move
            log_accept_prob = log_q_prop - A['adapt']['log_q']
            #log_accept_prob = log_q_prop - A['adapt']['log_q']
            
            # accepting the move or not
            u = jrandom.uniform(key=subkey2)
            accept = (jnp.log(u) < log_accept_prob)
            #accept = 1

            # making any needed changes
            A['X'] = jnp.array( accept*X_prop + (1-accept)*A['X'], dtype=bool) 
            A['U_low'] = accept*U_low_prop + (1-accept)*A['U_low']
            A['U_upp'] = accept*U_upp_prop + (1-accept)*A['U_upp']
            A['adapt']['log_q'] = accept*log_q_prop + (1-accept)*A['adapt']['log_q']
            A['accept_X'] += accept/hyper

            # returning A
            return A

        # function to update X
        def update_X_inside (A):

            # list of inputs:
            # A - big dictionary

            # calculate a new U_low and U_upp
            A = U_bounds_prop(A)

            # updating X, K_latent times
            A = jlax.fori_loop(0,hyper,update_X_single,A)

            # returning A
            return A
        
        # returning the function
        return update_X_inside
    
    # returning the function
    return update_X_maker_rippler_hybrid_alt