# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom
import jax.lax as jlax

# importing other functions
import rippler_fns.U_bounds as U_bounds
import rippler_fns.U_star_from_U_partial as U_star_from_U_partial
import rippler_fns.X_star_from_U_star_partial as X_star_from_U_star_partial
#import rippler_fns.X_star_from_U_star as X_star_from_U_star

# function to create the funciton to update X
def update_X_maker_rippler_partial (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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

    # making the functions
    U_bounds_prop = U_bounds.U_bounds_maker(T, N, S, Q_fn)
    prop_U = U_star_from_U_partial.prop_U_maker(T, N, hyper)
    X_from_U = X_star_from_U_star_partial.X_from_U_maker(T, N, S, D, initial_state, Q_fn, hyper)
    #X_from_U = X_star_from_U_star.X_from_U_maker(T, N, S, D, initial_state, Q_fn)
        
    # function to run one single latent variable update
    def update_X_single (k_latent:int, A):

        # list of inputs:
        # k_latent - latent variable update counter
        # A - big dictionary
        
        # splitting the key for use in the 7 random number draws
        # key2, subkey1 = jrandom.split(A['key'])
        # key3, subkey2 = jrandom.split(key2)
        # key4, subkey3 = jrandom.split(key3)
        # key5, subkey4 = jrandom.split(key4)
        # key6, subkey5 = jrandom.split(key5)
        # key7, subkey6 = jrandom.split(key6)
        # key_new, subkey7 = jrandom.split(key7)
        key_new, subkey1, subkey2, subkey3, subkey4, subkey5, subkey6, subkey7 = jrandom.split(A['key'],8)
        A['key'] = key_new

        # choosing which individuals are non-centred
        indiv_noncentred = jrandom.choice(key=subkey1, a=jnp.arange(N,dtype=jnp.int32), shape=(hyper[1],), replace=0)
        indiv_constant = jnp.setdiff1d(jnp.arange(N,dtype=jnp.int32), indiv_noncentred, size=(N-hyper[1]))

        # sampling a random number matrix U
        U = jrandom.uniform(key=subkey2, shape=(T,N), minval=A['U_low'], maxval=A['U_upp'])

        # proposing a new random number matrix U_prop
        U_prop = prop_U (U, A['U_low'], A['U_upp'], indiv_noncentred, subkey3, subkey4, subkey5, subkey6)

        # from U_prop we find X_prop, U_low_prop, U_upp_prop
        X_prop, U_low_prop, U_upp_prop = X_from_U (U_prop, A['theta'], indiv_constant, A['X'])
        #X_prop, U_low_prop, U_upp_prop = X_from_U (U_prop, A['theta'])

        # calculating the probability of accepting the move
        log_accept_prob = ll_Y(A['theta'], X_prop) - ll_Y(A['theta'], A['X'])
        log_accept_prob += jnp.sum(jnp.log(U_upp_prop[:,indiv_constant]-U_low_prop[:,indiv_constant])) - jnp.sum(jnp.log(A['U_upp'][:,indiv_constant]-A['U_low'][:,indiv_constant]))
        log_accept_prob += (-1)*(jnp.log(hyper[1]*T+jnp.sum(U_low_prop[:,indiv_noncentred]-U_upp_prop[:,indiv_noncentred])) - jnp.log(hyper[1]*T+jnp.sum(A['U_low'][:,indiv_noncentred]-A['U_upp'][:,indiv_noncentred])))

        # accepting the move or not
        u = jrandom.uniform(key=subkey7)
        accept = (jnp.log(u) < log_accept_prob)
        #accept = 1

        # making any needed changes
        A['X'] = jnp.array( accept*X_prop + (1-accept)*A['X'], dtype=bool) 
        A['U_low'] = accept*U_low_prop + (1-accept)*A['U_low']
        A['U_upp'] = accept*U_upp_prop + (1-accept)*A['U_upp']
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