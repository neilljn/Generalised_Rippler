# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax

# function to create the funciton to calculate X from U
def X_from_U_maker (T:int, N:int, S:int, D:int, initial_state:jnp.array, Q_fn_natural, Q_fn_forced):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # D - number of parameters
    # initial_state - initial conditions of the latent
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)

    # function to run the inside of the for loop:
    def X_from_U_loop (t:int, B:jnp.array):

        # list of inputs:
        # t - current times-step
        # B - array containing X_prop, U_low_prop, U_upp_prop

        # finding x_curr from B
        x_curr = B[0,t]

        # finding U and theta from B
        U_t = B[3,t,:,0]
        theta = B[4,:D,0,0]
        log_q = B[4,0,1,0]

        # calculate the current Q matrix
        Q = Q_fn_forced(t, theta, x_curr)

        # calculating P based on Q
        Q_row_sums = jnp.sum(Q,axis=2)
        Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
        P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
        P_row_sums = jnp.sum(P,axis=2)
        P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)

        # calculating the cumulative sum across the rows of P
        cumsum_P = jnp.cumsum(P,axis=2)

        # generating the random numbers needed for transitions
        u_curr_matrix = jnp.tile(U_t,(S,1))

        # determining which transitions occur and applying transitions to the state
        cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
        cumsum_P_indiv = cumsum_P_indiv.at[-1].set(jnp.ones(N))
        #cumsum_P_indiv = jnp.zeros(((S,N)))
        cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))
        x_next = jnp.transpose((cumsum_P_indiv_0 <= u_curr_matrix) * (u_curr_matrix < cumsum_P_indiv))

        # probability bounds
        U_low = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv_0),axis=1)
        U_upp = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv),axis=1)
        prob_forced_vec = U_upp-U_low

        # probabilites for the natural version of events
        Q = Q_fn_natural(t, theta, x_curr)
        Q_row_sums = jnp.sum(Q,axis=2)
        Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
        P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
        P_row_sums = jnp.sum(P,axis=2)
        P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)
        cumsum_P = jnp.cumsum(P,axis=2)
        cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
        cumsum_P_indiv = cumsum_P_indiv.at[-1].set(jnp.ones(N))
        cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))
        U_low_natural = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv_0),axis=1)
        U_upp_natural = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv),axis=1)
        prob_natural_vec = U_upp_natural-U_low_natural

        # adding the total log prob of the centred individuals
        centred_indivs = (prob_forced_vec != prob_natural_vec)
        probs_centred_indivs = centred_indivs * prob_natural_vec
        log_q += jnp.sum(jnp.log(probs_centred_indivs + (1-centred_indivs)))
        U_low = U_low*(1-centred_indivs)
        U_upp = U_upp*(1-centred_indivs) + centred_indivs

        # storing the state
        B = B.at[0,t+1].set(x_next)
        B = B.at[1,t,:,0].set(U_low)
        B = B.at[2,t,:,0].set(U_upp)
        B = B.at[4,0,1,0].set(log_q)

        # returning the output
        return B 
    
    # the function that calculates X from U
    def X_from_U (U:jnp.array, theta:jnp.array):

        # list of inputs:
        # U - random number matrix
        # theta - 1-D array of parameters for the Q array

        # setting the initial state
        x_curr = initial_state

        # creating an empty array for storage
        X = jnp.full((T+1,N,S),jnp.nan)
        #U_low = jnp.full((T,N),jnp.nan)
        #U_upp = jnp.full((T,N),jnp.nan)
        U_low = jnp.full((T+1,N,S),jnp.nan)
        U_upp = jnp.full((T+1,N,S),jnp.nan)
        U_big = jnp.full((T+1,N,S),jnp.nan)
        theta_big = jnp.full((T+1,N,S),jnp.nan)

        # storing the inital conditions
        X = X.at[0].set(x_curr)

        # storing U and theta
        U_big = U_big.at[:T,:,0].set(U)
        theta_big = theta_big.at[:D,0,0].set(theta)
        theta_big = theta_big.at[0,1,0].set(0)

        # combining X, U_upp, and U_low
        B = jnp.array([X,U_low,U_upp,U_big,theta_big])

        # running the simulation
        B = jlax.fori_loop(0,T,X_from_U_loop,B)

        # splitting A back up
        X_prop = B[0]
        U_low_prop = B[1,:T,:,0]
        U_upp_prop = B[2,:T,:,0]
        log_q_prop = B[4,0,1,0]

        # returing the states and random numbers over time
        return X_prop, U_low_prop, U_upp_prop, log_q_prop
    
    # return function
    return X_from_U