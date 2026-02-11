# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax

# function to make the function for the U bounds
def U_bounds_maker (T:int, N:int, S:int, Q_fn_natural, Q_fn_forced):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    
    # function to run the inside of the for loop
    def U_bounds_loop (t:int, A):

        # list of inputs:
        # t - current times-step
        # A - big dictionary

        # finding x_curr from X
        x_curr = A['X'][t]
        x_next = A['X'][t+1]

        # calculate the current Q matrix
        Q = Q_fn_forced(t, A['theta'], x_curr)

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
        prob_forced_vec = U_upp-U_low

        # probabilites for the natural version of events
        Q = Q_fn_natural(t, A['theta'], x_curr)
        Q_row_sums = jnp.sum(Q,axis=2)
        Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
        P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
        P_row_sums = jnp.sum(P,axis=2)
        P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)
        cumsum_P = jnp.cumsum(P,axis=2)
        cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
        cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))
        U_low_natural = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv_0),axis=1)
        U_upp_natural = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv),axis=1)
        prob_natural_vec = U_upp_natural-U_low_natural

        # adding the total log prob of the centred individuals
        centred_indivs = (prob_forced_vec != prob_natural_vec)
        probs_centred_indivs = centred_indivs * prob_natural_vec
        log_q = jnp.sum(jnp.log(probs_centred_indivs + (1-centred_indivs)))
        U_low = U_low*(1-centred_indivs)
        U_upp = U_upp*(1-centred_indivs) + centred_indivs

        # updating A
        A['U_low'] = A['U_low'].at[t].set(U_low)
        A['U_upp'] = A['U_upp'].at[t].set(U_upp)
        A['adapt']['log_q'] += log_q

        # returning the updated A
        return A

    # function to calculate the U bounds from X
    def U_bounds (A:jnp.array) :

        # list of inputs
        # A - big dictionary

        # setting U_low and U_upp to empty
        A['U_low'] = jnp.full((T,N),jnp.nan)
        A['U_upp'] = jnp.full((T,N),jnp.nan)
        A['adapt']['log_q'] = 0

        # running the for loop
        A = jlax.fori_loop(0,T,U_bounds_loop,A)

        # returning the updated A
        return A
    
    # returning U_bounds function
    return U_bounds