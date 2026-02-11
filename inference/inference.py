# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax
from jax import jit

# function for the overall MCMC algorithm
def inference (K:int, T:int, N:int, S:int, D:int, theta_start:jnp.array, X_start:jnp.array, initial_state:jnp.array, ll_Y, l_prior_theta, Q_fn, update_theta_maker, update_X_maker, adapt_start, hyper, key):

    # list of inputs:
    # K - number of overall MCMC iterations
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # D - number of parameters
    # theta_start - starting value of the parameters
    # X_start - starting value of the latent variables
    # initial_state - initial conditions of the latent
    # ll_Y - function of log likelihood of observed data (theta, X -> float)
    # l_prior_theta - function of the log of the prior distribution of theta (theta -> float)
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    # update_theta_maker - function create the function to update the parameters (theta, X -> theta, accept)
    # update_X_maker - function to create the function to update the latent variables (theta, X -> X, accept)
    # adapt_start - dict of starting values for adaptive terms used in the theta and X updates
    # hyper - dict of hyperparameters used in the theta and X updates
    # key - jax-style key for random numbers

    # making the current values equal to the initial values
    theta = theta_start
    X = X_start
    adapt = adapt_start

    # creating arrays for storage
    theta_store = jnp.full((K+1,D),jnp.nan)
    X_store = jnp.full((K+1,T+1,N,S),jnp.nan)
    theta_store = theta_store.at[0].set(theta)
    X_store = X_store.at[0].set(X)

    # the number of acceptances in the M-H steps (if applicable)
    accept_theta = 0
    accept_X = 0

    # function of the log likelihood of the transmission model given the parameters (theta, X -> float)
    def ll_X (theta:jnp.array, X:jnp.array):

        # list of inputs:
        # theta - parameter array
        # X - transmission outcome array

        # function to run the inside of the for loop
        def ll_X_loop (t:int, log_like:float):

            # list of inputs:
            # t - current times-step
            # log_like - log likelihood of X given theta

            # finding x_curr from X
            x_curr = X[t]
            x_next = X[t+1]

            # calculate the current Q matrix
            Q = Q_fn(t, theta, x_curr)

            # calculating P based on Q
            Q_row_sums = jnp.sum(Q,axis=2)
            Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
            P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
            P_row_sums = jnp.sum(P,axis=2)
            P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)

            # calculating the cumulative sum across the rows of P
            cumsum_P = jnp.cumsum(P,axis=2)

            # determining the probability of the transitions
            cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
            cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))

            # calculating U_low and U_upp
            U_low = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv_0),axis=1)
            U_upp = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv),axis=1)

            # calculating the total log probability
            log_prob = jnp.sum(jnp.log(U_upp-U_low))

            # adding this to the log likelihood
            log_like += log_prob

            # returning the new log likelihood
            return log_like
        
        # running the for loop
        log_like = jlax.fori_loop(0,T,ll_X_loop,0)

        # returning the log likelihood
        return log_like

    # creating the functions to update the parameters and latent variables
    update_theta = update_theta_maker(T, N, S, D, initial_state, ll_Y, ll_X, l_prior_theta, Q_fn, hyper)
    update_X = update_X_maker(T, N, S, D, initial_state, ll_Y, ll_X, l_prior_theta, Q_fn, hyper)

    # creating the function for one single MCMC update
    def update_single (k:int, A:jnp.array):

        # list of inputs:
        # k - MCMC iteration number
        # A - the container of all the objects to be updated through the MCMC iterations

        # updating k
        A['k'] = k

        # updating theta
        A = update_theta(A)

        # updating X
        A = update_X(A)

        # storing updates
        A['theta_store'] = A['theta_store'].at[k+1].set(A['theta'])
        A['X_store'] = A['X_store'].at[k+1].set(A['X'])

        # returning the container
        return A

    # placeholders for U_low and U_upp
    U_low = jnp.full((T,N),jnp.nan)
    U_upp = jnp.full((T,N),jnp.nan)

    # the container of all the objects to be updated through the MCMC iterations
    A = {'k':0, 'theta': theta, 'X': X, 'adapt':adapt, 'U_low':U_low, 'U_upp':U_upp, 'accept_theta': accept_theta, 'accept_X': accept_X, 'theta_store': theta_store, 'X_store': X_store, 'key':key}

    # performing the iterations
    A = jlax.fori_loop(0,K,update_single,A)

    # calculating the acceptance rates from the total number of acceptances
    A['accept_theta'] = A['accept_theta']/K
    A['accept_X'] = A['accept_X']/K

    # returning all of the ojects that were updated through the MCMC
    return A

# creating the just in time version
inference_jit = jit(inference, static_argnames=["K", "T", "N", "S", "D", "ll_Y", "l_prior_theta", "Q_fn", "update_theta_maker", "update_X_maker", "hyper"])