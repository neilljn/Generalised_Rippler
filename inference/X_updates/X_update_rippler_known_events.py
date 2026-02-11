# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom
import jax.lax as jlax

# importing other functions
import rippler_fns.U_bounds_known_events as U_bounds_known_events
import rippler_fns.U_star_from_U as U_star_from_U
import rippler_fns.X_star_from_U_star_known_events as X_star_from_U_star_known_events
#import rippler_fns.X_star_from_U_star as X_star_from_U_star

# function to create the function to create the function to update X
def update_X_maker_rippler_known_events_maker(Q_fn_forced):

    # function to create the funciton to update X
    def update_X_maker_rippler_known_events (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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

        # the redefining Q
        Q_fn_natural = Q_fn

        # making the functions
        U_bounds_prop = U_bounds_known_events.U_bounds_maker(T, N, S, Q_fn_natural, Q_fn_forced)
        prop_U = U_star_from_U.prop_U_maker(T, N)
        X_from_U = X_star_from_U_star_known_events.X_from_U_maker(T, N, S, D, initial_state, Q_fn_natural, Q_fn_forced)
            
        # function to run one single latent variable update
        def update_X_single (k_latent:int, A):

            # list of inputs:
            # k_latent - latent variable update counter
            # A - big dictionary
            
            # splitting the key for use in the 6 random number draws
            # key2, subkey1 = jrandom.split(A['key'])
            # key3, subkey2 = jrandom.split(key2)
            # key4, subkey3 = jrandom.split(key3)
            # key5, subkey4 = jrandom.split(key4)
            # key6, subkey5 = jrandom.split(key5)
            # key_new, subkey6 = jrandom.split(key6)
            key_new, subkey1, subkey2, subkey3, subkey4, subkey5, subkey6 = jrandom.split(A['key'],7)
            A['key'] = key_new

            # sampling a random number matrix U
            U = jrandom.uniform(key=subkey1, shape=(T,N), minval=A['U_low'], maxval=A['U_upp'])

            # proposing a new random number matrix U_prop
            U_prop = prop_U (U, A['U_low'], A['U_upp'], subkey2, subkey3, subkey4, subkey5)

            # from U_prop we find X_prop, U_low_prop, U_upp_prop
            X_prop, U_low_prop, U_upp_prop, log_q_prop = X_from_U (U_prop, A['theta'])

            # calculating the probability of accepting the move
            log_accept_prob = log_q_prop - A['adapt']['log_q'] + jnp.log(N*T+jnp.sum(A['U_low']-A['U_upp'])) - jnp.log(N*T+jnp.sum(U_low_prop-U_upp_prop))
            
            # accepting the move or not
            u = jrandom.uniform(key=subkey6)
            accept = (jnp.log(u) < log_accept_prob)

            # making any needed changes
            A['adapt']['ripple_size'] = A['adapt']['ripple_size'].at[A['adapt']['k_total']].set(jnp.sum(jnp.absolute(X_prop-A['X']))/2)
            A['adapt']['accept_X_vec'] = A['adapt']['accept_X_vec'].at[A['adapt']['k_total']].set(accept)
            A['adapt']['k_total'] += 1
            A['X'] = jnp.array( accept*X_prop + (1-accept)*A['X'], dtype=bool) 
            A['U_low'] = accept*U_low_prop + (1-accept)*A['U_low']
            A['U_upp'] = accept*U_upp_prop + (1-accept)*A['U_upp']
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
    return update_X_maker_rippler_known_events