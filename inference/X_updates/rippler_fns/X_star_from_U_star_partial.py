# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax

# function to create the funciton to calculate X from U
def X_from_U_maker (T:int, N:int, S:int, D:int, initial_state:jnp.array, Q_fn, hyper):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # D - number of parameters
    # initial_state - initial conditions of the latent
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    # hyper - tuple of hyperparameters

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
        indiv_constant = jnp.array(B[5,0,:(N-hyper[1]),0],dtype=jnp.int32)
        x_prev_curr_indiv_constant = jnp.array(B[6,t+1,indiv_constant], dtype=bool)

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

        # generating the random numbers needed for transitions
        u_curr_matrix = jnp.tile(U_t,(S,1))

        # determining which transitions occur and applying transitions to the state
        cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
        cumsum_P_indiv = cumsum_P_indiv.at[-1].set(jnp.ones(N))
        #cumsum_P_indiv = jnp.zeros(((S,N)))
        cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))
        x_curr = jnp.transpose((cumsum_P_indiv_0 <= u_curr_matrix) * (u_curr_matrix < cumsum_P_indiv))

        # making sure the constant individuals are constant
        x_curr = x_curr.at[indiv_constant].set(x_prev_curr_indiv_constant)

        # storing the state
        B = B.at[0,t+1].set(x_curr)
        B = B.at[1,t,:,0].set(jnp.sum(x_curr*jnp.transpose(cumsum_P_indiv_0),axis=1))
        B = B.at[2,t,:,0].set(jnp.sum(x_curr*jnp.transpose(cumsum_P_indiv),axis=1))

        # returning the output
        return B 
    
    # the function that calculates X from U
    def X_from_U (U:jnp.array, theta:jnp.array, indiv_constant:jnp.array, X_prev:jnp.array):

        # list of inputs:
        # U - random number matrix
        # theta - 1-D array of parameters for the Q array
        # indiv_constant - individuals to remain constant
        # X_prev - current value of X
        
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
        indiv_constant_big = jnp.full((T+1,N,S),jnp.nan)

        # storing the inital conditions
        X = X.at[0].set(x_curr)

        # storing U and theta
        U_big = U_big.at[:T,:,0].set(U)
        theta_big = theta_big.at[:D,0,0].set(theta)
        indiv_constant_big = indiv_constant_big.at[0,:(N-hyper[1]),0].set(indiv_constant)

        # combining X, U_upp, and U_low
        B = jnp.array([X,U_low,U_upp,U_big,theta_big,indiv_constant_big,X_prev])

        # running the simulation
        B = jlax.fori_loop(0,T,X_from_U_loop,B)

        # splitting A back up
        X_prop = B[0]
        U_low_prop = B[1,:T,:,0]
        U_upp_prop = B[2,:T,:,0]

        # returing the states and random numbers over time
        return X_prop, U_low_prop, U_upp_prop
    
    # return function
    return X_from_U