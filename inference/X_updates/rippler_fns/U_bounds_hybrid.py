# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax

# function to make the function for the U bounds
def U_bounds_maker (T:int, N:int, S:int, Q_fn, Y_probs_fn):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    # Y_probs_fn - function of the Y probabilities array at any given point in time (theta -> jnp.array)
    
    # function to run the inside of the for loop
    def U_bounds_loop (t:int, A):

        # list of inputs:
        # t - current times-step
        # A - big dictionary

        # finding x_curr from X
        x_curr = A['X'][t]
        x_next = A['X'][t+1]

        # calculate the current Q matrix
        Q = Q_fn(t, A['theta'], x_curr)

        # calculating P based on Q
        Q_row_sums = jnp.sum(Q,axis=2)
        Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
        P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
        P_row_sums = jnp.sum(P,axis=2)
        P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)

        # calculating the Y array
        Y_probs_t = A['adapt']['Y_probs_array'][t]

        # multiplying in the observation probabilites
        #P = P*jnp.repeat(Y_probs_t,(S)).reshape((N,S,S))
        P = P*jnp.tile(Y_probs_t,reps=(S)).reshape((N,S,S))
        #P = P*jnp.ones((N,S,S))

        # normalising
        P_row_sums = jnp.sum(P,axis=2)
        P = P/jnp.repeat(P_row_sums,(S)).reshape((N,S,S))
        #P = P/jnp.tile(P_row_sums,reps=(S)).reshape((N,S,S))
        P = jnp.nan_to_num(P,nan=0)

        # calculating the cumulative sum across the rows of P
        cumsum_P = jnp.cumsum(P,axis=2)

        # determining the probability of the transitions
        cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
        #cumsum_P_indiv = cumsum_P_indiv.at[-1].set(jnp.ones(N))
        cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))

        # calculating U_low and U_upp
        U_low = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv_0),axis=1)
        U_upp = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv),axis=1)
        #log_q = jnp.sum(jnp.log(jnp.sum(x_next*P_row_sums,axis=1)))
        log_q = jnp.sum(jnp.log(jnp.sum(x_curr*P_row_sums,axis=1)))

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
        A['adapt']['Y_probs_array'] = Y_probs_fn(A['theta'])

        # running the for loop
        A = jlax.fori_loop(0,T,U_bounds_loop,A)

        # returning the updated A
        return A
    
    # returning U_bounds function
    return U_bounds