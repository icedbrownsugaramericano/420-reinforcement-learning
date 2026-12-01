import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


env = gym.make("FrozenLake-v1", is_slippery = False)

## Q-Table
Q = np.ones((env.observation_space.n, env.action_space.n))


## Initial Parameters 
learn_rate = 0.8
discount = 0.99 # immediate vs delayed gratification
epsilon = 1.0
epochs = 10000
max_steps = 100

successes = 0
success_log = []

## Training Loops 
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

        ## Bellman 
        if done:
            target = reward
        else:
            target = reward + discount * np.max(Q[next_state])

        Q[state, action] += learn_rate * (target - Q[state, action])
        state = next_state
        
        if done:
            if reward == 1:
                successes += 1
            break

    success_log.append(successes / (e + 1))
    epsilon = max(0.0, epsilon * 0.9995)

    if (e + 1) % 1000 == 0:
        print(f"Episode {e + 1}: "
              f"Success Rate = {successes / (e + 1):.2%}")
env.close()


## Print Results, can also be uploaded to a new file?

print(f"Success rate: {successes / epochs:.2%}")
print("Training complete! Learned Q-Table:")
print(Q)


## TESTING
wins = 0
eval_episodes = 1000

for _ in range(eval_episodes):

    state, _ = env.reset()
    done = False

    while not done:

        action = np.argmax(Q[state])

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated
        state = next_state

    if reward == 1:
        wins += 1

print(f"Evaluation Accuracy: {wins/eval_episodes:.2%}")


## Plot Learning Curve 

plt.plot(success_log)
plt.xlabel("Epoch")
plt.ylabel("Success Rate")
plt.title ("Q-Learning Progress in Frozen-Lake Environment")
plt.grid(True)
plt.show()


## Demo
demo_env = gym.make("FrozenLake-v1", is_slippery = False, render_mode = "human")
state, _ = demo_env.reset()

done = False
total_reward = 0

while not done:
    action = np.argmax(Q[state, :])
    next_state, reward, terminated, truncated, _ = demo_env.step(action)
    done = terminated or truncated 
    total_reward += reward
    state = next_state

print(f"Reward Obtained: {total_reward}")

demo_env.close()