# DQN Training and Hyperparameter Optimization

## Methodology

We implemented and trained Deep Q-Network (DQN) agents for the cybersecurity defense environment using Stable-Baselines3. Hyperparameter tuning was performed through systematic experiments involving the discount factor (gamma), learning rate, and exploration fraction. Initial experiments used 100,000 training timesteps and a fixed random seed (42).

Based on the tuning results, we selected gamma = 0.99 and exploration fraction = 0.3, with learning rates of 0.0001 for Medium and 0.001 for Hard. These configurations were subsequently trained for 1,000,000 timesteps using three independent random seeds (42, 123, and 456) per difficulty level.

## Training Results

On Medium difficulty, all three runs demonstrated substantial improvements in episode reward. The mean reward across seeds increased from approximately −1548.75 during the first 100 episodes to −699.07 during the final 100 episodes. The learning curves showed similar improvement patterns across seeds, followed by a relatively stable performance range after approximately 400,000–500,000 timesteps.

On Hard difficulty, the mean reward increased from approximately −1886.25 to −1405.55. However, the learning curves exhibited considerable fluctuations throughout later training, and performance did not consistently stabilize. Some runs achieved better intermediate training rewards than their final rewards.

## Discussion and Limitations

The results suggest that DQN learns useful behavior on both levels, with substantially more consistent optimization on Medium. Hard remains challenging, and training for additional timesteps does not necessarily guarantee continued improvement. Potential causes of instability include the difficulty of the environment and sensitivity to hyperparameter settings.

These results describe learning during training, not the performance of independently evaluated policies. Separate evaluation is necessary to determine how well the final trained models generalize across episodes and attack conditions.