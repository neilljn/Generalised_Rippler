# importing jax stuff
import jax.numpy as jnp
import jax.random as jrandom

# function to create the funciton to move an event (SIR model)
def move_maker(N:int, T:int, max_jump:int):

    # list of inputs:
    # N - number of individuals
    # T - number of time-points
    # max_jump - largest possible size of the move

    # function to move an event
    def move(X, subkey2, subkey3, subkey4):

        # calculating recovery and infection times
        infections = jnp.argmax(X[:,:,1],axis=0)
        recoveries = jnp.argmax(X[:,:,2],axis=0)
        
        # collecting into 1 event array
        events = jnp.full((2,N),jnp.nan)
        events = events.at[0].set(infections)
        events = events.at[1].set(recoveries)

        # setting initial events to never be moved
        events = events + jnp.nan_to_num(jnp.inf*(events==0),nan=0,posinf=jnp.inf)
        events = events.at[0,N-1].set(0)

        # randomly choosing an event
        choices = jnp.isfinite(events)
        num_choices = jnp.sum(choices)
        choices_1d = choices.reshape(2*N,)
        event_index_1d = jrandom.choice(subkey2,jnp.arange(2*N),p=choices_1d/num_choices)
        event_type = 1*(event_index_1d >= N)
        event_indiv = event_index_1d - N*(event_index_1d >= N)

        # time of the event
        event_time = events[event_type,event_indiv]

        # minimum and maximum possible times to move the event to
        time_min = jnp.max(jnp.array([1, event_time-max_jump, event_type*events[0,event_indiv]+1]))
        time_max = jnp.min(jnp.array([T, event_time+max_jump, (1-event_type)*events[1,event_indiv]-1+event_type*(T+1)]))

        # random number seed for the movement
        u = jrandom.uniform(subkey3)

        # proposing a new event time
        num_choices = time_max - time_min
        event_time_prop = time_min + jnp.floor(u*num_choices)
        event_time_prop = event_time_prop + (event_time_prop >= event_time)

        # new event array
        events_prop = events.at[event_type,event_indiv].set(event_time_prop)

        # reverse number of choices
        time_min_reverse = jnp.max(jnp.array([1, event_time_prop-max_jump, event_type*events[0,event_indiv]+1]))
        time_max_reverse = jnp.min(jnp.array([T, event_time_prop+max_jump, (1-event_type)*events[1,event_indiv]-1+event_type*(T+1)]))
        num_choices_reverse = time_max_reverse - time_min_reverse

        # calculating log_q
        log_q = jnp.log(num_choices) - jnp.log(num_choices_reverse)

        # calculating X_prop
        times = jnp.transpose(jnp.tile(jnp.arange(0,T+1),(N,1)))
        X_prop = jnp.full((T+1,N,3),jnp.nan)
        X_prop = X_prop.at[:,:,0].set(times < events_prop[0])
        X_prop = X_prop.at[:,:,1].set((times >= events_prop[0])*(times < events_prop[1]))
        X_prop = X_prop.at[:,:,2].set(times >= events_prop[1])

        # returning the proposed X and log_q
        return X_prop, log_q

    # returning the function
    return move