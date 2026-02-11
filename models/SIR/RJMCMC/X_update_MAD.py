# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom
import jax.lax as jlax

# importing other functions
import move as move
import add as add
import delete as delete

# function to create the function to update X (SIR model)
def update_X_maker_RJ (T:int, N:int, S:int, D:int, initial_state:jnp.array, ll_Y, ll_X, l_prior_theta, Q_fn, hyper):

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
    # hyper - dict of hyperparameters for use in the theta and X updates (number of latent updates, max jump size)

    # making the functions
    move_single = move.move_maker(N, T, hyper[1])
    #add_single = add.add_maker(N, T)
    #delete_single = delete.delete_maker(N, T)
    #changes = {move_single, add_single, delete_single}
        
    # function to run one single latent variable update
    def update_X_single (k_latent:int, A):

        # list of inputs:
        # k_latent - latent variable update counter
        # A - big dictionary
        
        # splitting the key for use in the random number draws
        key_new, subkey1, subkey2, subkey3, subkey4, subkey5 = jrandom.split(A['key'], 6)
        A['key'] = key_new

        # randomly choosing which update
        change_index = jrandom.choice(subkey1, jnp.arange(0,3))
        #change = changes[change_index]
        #change = move_single*(change_index==0) + add_single*(change_index==1) + delete_single*(change_index==2)
        #change = move_single

        # proposing a new X
        #X_prop, log_q = change(A['X'], subkey2, subkey3, subkey4)
        #X_prop = move_single(A['X'], subkey2, subkey3, subkey4)[0]*(change_index==0) + add_single(A['X'], subkey2, subkey3, subkey4)[0]*(change_index==1) + delete_single(A['X'], subkey2, subkey3, subkey4)[0]*(change_index==2)
        #log_q = move_single(A['X'], subkey2, subkey3, subkey4)[1]*(change_index==0) + add_single(A['X'], subkey2, subkey3, subkey4)[1]*(change_index==1) + delete_single(A['X'], subkey2, subkey3, subkey4)[1]*(change_index==2)
        X_prop, log_q = move_single(A['X'], subkey2, subkey3, subkey4)

        # calculating the probability of accepting the move
        log_accept_prob = ll_Y(A['theta'],X_prop) - ll_Y(A['theta'],A['X']) + ll_X(A['theta'],X_prop) - ll_X(A['theta'],A['X']) + log_q
        
        # accepting the move or not
        u = jrandom.uniform(key=subkey5)
        accept = (jnp.log(u) < log_accept_prob)

        # making any needed changes
        A['X'] = jnp.array( accept*X_prop + (1-accept)*A['X'], dtype=bool)
        A['accept_X'] += accept/hyper[0]

        # returning A
        return A

    # function to update X
    def update_X_inside (A):

        # list of inputs:
        # A - big dictionary

        # updating X, K_latent times
        A = jlax.fori_loop(0,hyper[0],update_X_single,A)

        # returning A
        return A
    
    # returning the function
    return update_X_inside