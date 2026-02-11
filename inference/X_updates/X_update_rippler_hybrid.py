# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom
import jax.lax as jlax

# importing other functions
import rippler_fns.U_bounds_hybrid as U_bounds_hybrid
import rippler_fns.U_star_from_U_multiple as U_star_from_U_multiple
import rippler_fns.X_star_from_U_star_hybrid as X_star_from_U_star_hybrid

# function to create the function to create the function to update X
def update_X_maker_rippler_hybrid_maker(Y_probs_fn):

    # function to create the funciton to update X
    def update_X_maker_rippler_hybrid (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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
        prop_U = U_star_from_U_multiple.prop_U_maker(T, N, hyper[1])
        X_from_U = X_star_from_U_star_hybrid.X_from_U_maker(T, N, S, D, initial_state, Q_fn, Y_probs_fn)
            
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
            #U_prop = jnp.array(U)
            #U_prop = jrandom.uniform(key=subkey1, shape=(T,N))
            # U_prop = jnp.array(U)
            # t_change = jrandom.randint(subkey2, (), 0, T)
            # j_change = jrandom.randint(subkey3, (), 0, N)
            # new_u = jrandom.uniform(subkey4)
            # U_prop = U_prop.at[t_change,j_change].set(new_u)

            # from U_prop we find X_prop, U_low_prop, U_upp_prop
            X_prop, U_low_prop, U_upp_prop, log_q_prop = X_from_U (U_prop, A['theta'])

            # calculating the probability of accepting the move
            log_accept_prob = log_q_prop - A['adapt']['log_q'] + jnp.log(N*T+jnp.sum(A['U_low']-A['U_upp'])) - jnp.log(N*T+jnp.sum(U_low_prop-U_upp_prop))
            #log_accept_prob = ll_Y(A['theta'],X_prop) - ll_Y(A['theta'],A['X']) + log_q_prop - A['adapt']['log_q'] + jnp.log(N*T+jnp.sum(A['U_low']-A['U_upp'])) - jnp.log(N*T+jnp.sum(U_low_prop-U_upp_prop))
            #log_accept_prob = log_q_prop - A['adapt']['log_q'] + hyper[1]*jnp.log(N*T+jnp.sum(A['U_low']-A['U_upp'])) - hyper[1]*jnp.log(N*T+jnp.sum(U_low_prop-U_upp_prop))

            # accepting the move or not
            u = jrandom.uniform(key=subkey6)
            accept = (jnp.log(u) < log_accept_prob)
            #accept = 1

            # making any needed changes
            ripple_size = jnp.sum(jnp.absolute(X_prop-A['X']))/2
            A['adapt']['ripple_size'] = A['adapt']['ripple_size'].at[A['adapt']['k_total']].set(ripple_size)
            A['adapt']['accept_X_vec'] = A['adapt']['accept_X_vec'].at[A['adapt']['k_total']].set(accept)
            A['adapt']['k_total'] += 1
            # bug_this_it = (jnp.floor(ripple_size)!=ripple_size) + (ripple_size==0)
            # A['adapt']['found_bugs'] += bug_this_it
            # A['adapt']['k_total_bug'] = (1-bug_this_it)*A['adapt']['k_total_bug'] + bug_this_it*A['adapt']['k_total']
            # A['adapt']['X_curr_bug'] = (1-bug_this_it)*A['adapt']['X_curr_bug'] + bug_this_it*A['X']
            # A['adapt']['X_prop_bug'] = (1-bug_this_it)*A['adapt']['X_prop_bug'] + bug_this_it*X_prop
            # A['adapt']['U_curr_bug'] = (1-bug_this_it)*A['adapt']['U_curr_bug'] + bug_this_it*U
            # A['adapt']['U_prop_bug'] = (1-bug_this_it)*A['adapt']['U_prop_bug'] + bug_this_it*U_prop

            # making any needed changes
            A['X'] = jnp.array( accept*X_prop + (1-accept)*A['X'], dtype=bool) 
            A['U_low'] = accept*U_low_prop + (1-accept)*A['U_low']
            A['U_upp'] = accept*U_upp_prop + (1-accept)*A['U_upp']
            A['adapt']['log_q'] = accept*log_q_prop + (1-accept)*A['adapt']['log_q']
            A['accept_X'] += accept/hyper[0]

            # returning A
            return A

        # function to update X
        def update_X_inside (A):

            # list of inputs:
            # A - big dictionary

            # calculate a new U_low and U_upp
            A = U_bounds_prop(A)

            # updating X, K_latent times
            A = jlax.fori_loop(0,hyper[0],update_X_single,A)

            # returning A
            return A
        
        # returning the function
        return update_X_inside
    
    # returning the function
    return update_X_maker_rippler_hybrid