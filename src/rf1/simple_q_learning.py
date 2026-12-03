import numpy as np
import gymnasium as gym

class Q_Learning:
    """
    Simple Q-Learning Class for one dimensional Action and Observation Spaces.
    """

    def __init__(self,
                 n_actions: int,
                 n_obs: int,
                 learning_rate: float,
                 exploration_rate: float,
                 discount_factor: float,
                 env: gym.wrappers.common.TimeLimit
                 )->None:
        self.q_table = np.zeros(shape=(n_obs, n_actions))
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.exploration_rate = exploration_rate
        self.discount_factor = discount_factor
        self.env = env


    def bellmans_eq(self,
                    current_state,
                    next_state,
                    action,
                    reward
                    )->float:
        """
        Calculates the new Q-Value.

        Keyword arguments:
        reward -- the archived reward: R(s,a)
        max_next_reward -- $max_a(Q(s',a))$
        discount_factor -- the set Discount Factor: ranks Relevance of future Return

        Returns:
        Float of the calculated Value
        """
        return self.learning_rate * (reward + self.discount_factor * self.discount_factor * np.max(self.q_table[next_state]) - self.q_table[current_state, action])


    def get_next_state(action: int, last_observation: int, n_cols: int = 4)->int:
        if action == 0:
            if last_observation % n_cols == 0:
                return last_observation
            else:
                return last_observation-1
        elif action == 1:
            if last_observation > n_cols:
                return last_observation-n_cols
            else:
                return last_observation
        elif action == 2:
            if last_observation % n_cols-1 == 0:
                return last_observation
            else:
                return last_observation+1
        elif action == 3:
            if last_observation > (n_cols-1)*n_cols:
                return last_observation+n_cols
            else:
                return last_observation

    def get_next_action(self, current_state):
        if np.random.rand() < self.exploration_rate:
            return np.random.randint(0, self.n_actions)
        else:
            return np.random.choice(
                np.flatnonzero(
                    np.isclose(self.q_table[current_state], self.q_table[current_state].max())))


    def epoch(self, current_state):
        terminated = truncated = False

        while not terminated or truncated:
            action = self.get_next_action(current_state)
            #next_state = self.get_next_state(action)
            next_state, reward, terminated, truncated, _ = self.env.step(action)

            #print(f"{current_state}, {action}")

            self.q_table[current_state, action] += self.bellmans_eq(
                current_state,
                next_state,
                action,
                reward
            )
            current_state = next_state

    def epoch_viz(self, current_state):
            terminated = truncated = False
    
            while not terminated or truncated:
                action = self.get_next_action(current_state)
                #next_state = self.get_next_state(action)
                next_state, _, terminated, truncated, _ = self.env.step(action)

                current_state = next_state


    def main(self, epochs: int, env_h):

        for i in range(epochs):
            obs, _ = self.env.reset()
            self.epoch(obs)
            print(i)
            print(self.q_table)

        for i in range(10):
            self.env=env_h
            self.exploration_rate=0.
            obs, _ = self.env.reset()
            self.epoch_viz(obs)
            


if __name__=="__main__":
    env = gym.make(
            'FrozenLake-v1',
            desc=None,
            map_name="4x4",
            is_slippery=False,
            # success_rate=3.0/3.0,
            # reward_schedule=(1, 0, 0),
            render_mode= "human"
        )

    env_h = gym.make(
                'FrozenLake-v1',
                desc=None,
                map_name="4x4",
                is_slippery=False,
                # success_rate=3.0/3.0,
                # reward_schedule=(1, 0, 0),
                # render_mode= "human"
            )
    
    q_learning = Q_Learning(n_actions = 4,
                            n_obs = 4*4,
                            learning_rate = 0.8,
                            exploration_rate = 0.2,
                            discount_factor = 0.9,
                            env = env)

    q_learning.main(10000, env_h)