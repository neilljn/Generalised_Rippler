# importing jax stuff
import jax.numpy as jnp
import jax.lax as jlax

# function to create the function for forward filtering
def forward_filtering_single_maker (T:int, N:int, S:int, D:int, initial_state:jnp.array, Q_fn, j:int, X:jnp.array, theta:jnp.array, Y_probs:jnp.array):

    # list of inputs:
    # T - number of time steps
    # N - number of individuals
    # S - number of states
    # D - number of parameters
    # initial_state - initial conditions of the latent
    # Q_fn - function of the Q array at any given point in time (t, theta, x_curr -> jnp.array)
    # j - individual to update
    # X - infection status of all individuals over all time points
    # theta - vector of model parameters
    # Y_probs - array of observation probs

    # function to run the inside of the for loop:
    def forward_filtering_single (t:int, forward_probs:jnp.array):

        # list of inputs:
        # t - current time-step
        # forward_probs - array (T+1 x S) for the forward probabilities

        # empty array for unnormalised log forward probs
        log_probs = jnp.full((S),jnp.nan)

        # function to find the forward probs for a single state
        def forward_filtering_state (s:int, log_probs:jnp.array):

            # list of inputs:
            # s - state
            # log_probs - array of unnormalised log forward probabilites

            # creating an array for the step 1 probs
            step_1_probs = jnp.full((S),jnp.nan)

            # function to find the log forward probs components for a single state
            def step_1_state (s_prev:int, step_1_probs:jnp.array):

                # list of inputs:
                # s_prev - state at time t-1
                # step_1_probs - array of components for the forward probabilities

                # setting individual j to be in state s_prev
                x_prev = X[t-1]
                x_prev = x_prev.at[j].set(jnp.zeros(S))
                x_prev = x_prev.at[j,s_prev].set(1)

                # calculate the current Q matrix
                Q = Q_fn(t, theta, x_prev)

                # calculating P based on Q
                Q_row_sums = jnp.sum(Q,axis=2)
                Q_row_sums_repeat = jnp.repeat(Q_row_sums,(S)).reshape((N,S,S))
                P = Q * (1-jnp.exp(-Q_row_sums_repeat)) / (Q_row_sums_repeat + (Q_row_sums_repeat==0))
                P_row_sums = jnp.sum(P,axis=2)
                P = P.at[:,jnp.arange(S),jnp.arange(S)].set(1-P_row_sums)

                # transmission probabilities for state s_prev to state s
                step_1_probs = step_1_probs.at[s_prev].set(P[j,s_prev,s])

                # returning the output
                return step_1_probs
            
            # running step_1_state for all previous states
            step_1_probs = jlax.fori_loop(0,S,step_1_state,step_1_probs)

            # final step 1 prob
            step_1_prob_final = jnp.sum(step_1_probs*forward_probs[t-1])

            # observation probability
            observation_prob = Y_probs[t-1,j,s]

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

            # calculating the cumulative sum across the rows of P
            cumsum_P = jnp.cumsum(P,axis=2)

            # determining the probability of the transitions
            cumsum_P_indiv = jnp.einsum('ijk,ij->ki',cumsum_P,x_curr)
            cumsum_P_indiv_0 = jnp.vstack((jnp.zeros(N),cumsum_P_indiv[:-1]))

            # calculating the log probabilities of the remaining chains
            x_next = X[t+1]
            next_probs = jnp.sum(x_next*jnp.transpose(cumsum_P_indiv),axis=1) - jnp.sum(x_next*jnp.transpose(cumsum_P_indiv_0),axis=1)
            log_next_probs = jnp.log(next_probs)
            log_next_probs = log_next_probs.at[j].set(0)

            # calaculating the log prob
            log_prob_single = jnp.sum(log_next_probs) + jnp.log(observation_prob) + jnp.log(step_1_prob_final)
            #log_prob_single = jnp.log(observation_prob) + jnp.log(step_1_prob_final)

            # saving the log prob
            log_probs = log_probs.at[s].set(log_prob_single)

            # returning the unnormalised log probs
            return log_probs

        # calculating the unnormalised log probs
        log_probs = jlax.fori_loop(0,S,forward_filtering_state,log_probs)

        # normalising the probabilities
        log_probs_matrix_row = jnp.tile(log_probs,reps=(S,1))
        log_probs_matrix_col = jnp.transpose(log_probs_matrix_row)
        log_probs_matrix_dif = jnp.nan_to_num(log_probs_matrix_col-log_probs_matrix_row,nan=0)
        normalised_probs = 1/jnp.sum(jnp.exp(log_probs_matrix_dif),axis=0)
        #normalised_probs = jnp.exp(log_probs)
        #normalised_probs = normalised_probs/jnp.sum(normalised_probs)

        # saving the forward probabilities
        forward_probs = forward_probs.at[t].set(normalised_probs)

        # returning the output
        return forward_probs
    
    # return function
    return forward_filtering_single