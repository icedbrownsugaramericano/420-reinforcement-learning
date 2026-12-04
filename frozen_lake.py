## Code developed by Mercury Ming, debugged with CoPilot University of Waterloo 


import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


## AGENT TRAINING 
def training(env, epochs, max_steps, learn_rate, discount, epsilon, epsilon_decay, min_epsilon): 

    Q = np.ones((env.observation_space.n, env.action_space.n))

    successes = 0
    success_log = []


    for e in range(epochs):
        state, _ = env.reset(seed = 42)

        for _ in range(max_steps):
            if np.random.uniform(0, 1) < epsilon: 
                action = env.action_space.sample()

            else: 
                action = np.argmax(Q[state, :])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            ## Bellman 
            if done:
                target = reward
            else:
                target = reward + discount * np.max(Q[next_state])

            Q[state, action] += learn_rate * (target - Q[state, action])
            state = next_state
            
            if done:
                if reward == 1:
                    successes += reward
                break

        success_log.append(successes / (e + 1))
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

    return Q, success_log


## AGENT ACCURACY
def eval_accuracy(env, Q, episodes):
    wins = 0

    for _ in range(episodes):

        state, _ = env.reset()
        done = False

        while not done:

            action = np.argmax(Q[state])
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state

        if reward == 1:
            wins += 1
    
    return wins / episodes


## LEARNING CURVE PLOT
def fl_plot(success_log):
    plt.plot(success_log)
    plt.xlabel("Epoch")
    plt.ylabel("Success Rate")
    plt.title ("Q-Learning Progress in Frozen-Lake Environment")
    plt.grid(True)
    plt.show()


## HUMAN RENDER DEMO
def demo(env_name, Q):
    env = gym.make(env_name, is_slippery = False, render_mode = "human")
    state, _ = env.reset(seed = 42)

    done = False

    while not done:
        action = np.argmax(Q[state, :])
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated 
        state = next_state

    env.close()

## ==========================================================================

## FUNCTION CALLS !! 

env = gym.make("FrozenLake-v1", is_slippery = False)
env_name = "FrozenLake-v1"

set_1 = {
    "epochs":10000,
    "max_steps":100, 
    "learn_rate":0.8,
    "discount":0.99,
    "epsilon":1.0,
    "epsilon_decay":0.9995,
    "min_epsilon":0.0,
    "eval_episodes":1000
}


Q, success_log = training(env, set_1["epochs"], set_1["max_steps"], set_1["learn_rate"], set_1["discount"], 
                          set_1["epsilon"], set_1["epsilon_decay"], set_1["min_epsilon"])
accuracy = eval_accuracy(env, Q, set_1["eval_episodes"])

size = int(np.sqrt(env.observation_space.n))
arrows = ["←", "↓", "→", "↑"]
policy = np.argmax(Q, axis=1)
policy_grid = np.array(
    [arrows[a] for a in policy]).reshape(size, size)

with open("rl_results.txt", "w", encoding = "utf-8") as file:
    file.write(f"Evaluation Accuracy: {accuracy:.2%}\n\n"
               f"Q-Table:\n{Q}\n\n"
               f"Rule Grid:\n{policy_grid}")

fl_plot(success_log)
demo(env_name, Q)

env.close()