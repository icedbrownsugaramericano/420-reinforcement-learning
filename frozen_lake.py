import gymnasium as gym
import numpy as np

env = gym.make("FrozenLake-v1", is_slippery = False, render_mode = "human")
Q = np.zeros((env.observation_space.n, env.action_space.n))

learn_rate = 20 # ts what speeds things up
discount = 1 # immediate vs delayed gratification
epsilon = 0.1
epochs = 10000
max_steps = 100

for e in range(epochs):
    state, _ = env.reset()
    done = False 

    for _ in range(max_steps):
        if np.random.uniform(0, 1) < epsilon: 
            action = env.action_space.sample()

        else: 
            action = np.argmax(Q[state, :])

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        ## Bellman !!
        Q[state, action] = Q[state, action] + learn_rate * (reward + discount * np.max(Q[next_state,:]) - Q[state, action])

        state = next_state

        if done:
            break

state = env.reset()
done = False
total_reward = 0

while not done:
    action = np.argmax(Q[state, :])
    next_state, reward, done, _ = env.step(action)
    total_reward += reward
    state = next_state
    env.render()