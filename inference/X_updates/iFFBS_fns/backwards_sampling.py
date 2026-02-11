# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax

# function to create the function for backwards sampling
def backwards_sampling_single_maker (T:int, N:int, S:int, D:int, initial_state:jnp.array, Q_fn, j:int, forward_probs:jnp.array, U:jnp.array, X:jnp.array, theta:jnp.array):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # D - number of parameters
    # initial_state - initial conditions of the latent
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    # j - individual to update
    # forward_probs - array of normalised forward probabilites
    # U - random number vector
    # X - infection status of all individuals over all time points
    # theta - vector of model parameters

    # function to run the inside of the for loop:
    def backwards_sampling_single (time_index:int, X_j_prop:jnp.array):

        # list of inputs:
        # time_index - T minus the current time-step
        # X_j_prop - array (T+1 x S) for the new infection history of individual j

        # calculating t (should be from T-1 to 1)
        t = T-1-time_index

        # the next state
        s_next = jnp.argmax(X_j_prop[t+1])

        # function to find the next prob for a single state
        def next_prob_state(s:int, next_probs:jnp.array):

            # list of inputs:
            # s - state
            # next_probs - array of probabilities of moving from state s to state s_curr at time t
            
            # setting individual j to be in state s
            x_curr = X[t]
            x_curr = x_curr.at[j].set(jnp.zeros(S))
            x_curr = x_curr.at[j,s].set(1)

            # calculate the current Q matrix
            Q = Q_fn(t, theta, x_curr)

            # calculating P based on Q
            Q_row_sums = jnp.sum(Q,axis=2)
            Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
            P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
            P_row_sums = jnp.sum(P,axis=2)
            P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)

            # finding the probability of interest
            prob_interest = P[j,s,s_next]
            next_probs = next_probs.at[s].set(prob_interest)

            # returning the output
            return next_probs

        # probabilites of ending up in the state at time t+1 from 
        next_probs = jnp.full((S),jnp.nan)
        next_probs = jlax.fori_loop(0,S,next_prob_state,next_probs)

        # calculating backwards probabilites
        backwards_probs = next_probs * forward_probs[t]
        #backwards_probs = forward_probs[t]

        # normalising backwards probabilities
        sum_backwards_probs = jnp.sum(backwards_probs)
        backwards_probs = backwards_probs/sum_backwards_probs

        # sampling from the backward probabilities
        cumsum_probs = jnp.cumsum(backwards_probs)
        cumsum_probs = cumsum_probs.at[-1].set(1)
        cumsum_probs_0 = jnp.hstack((0,cumsum_probs[:-1]))
        X_j_prop_t = (cumsum_probs_0 <= U[t-1]) * (U[t-1] < cumsum_probs)
        X_j_prop = X_j_prop.at[t].set(X_j_prop_t)

        # returning the output
        return X_j_prop
    
    # return function
    return backwards_sampling_single