import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import argparse
import pygame
import random
import numpy as np
from collections import deque
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Lambda, Add, Subtract
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

CELL_SIZE = 20
SPEED = 40
WIDTH = 400
HEIGHT = 400
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED   = (255, 0, 0)
GREEN = (0, 255, 0)

UP    = (0, -1)
DOWN  = (0, 1)
LEFT  = (-1, 0)
RIGHT = (1, 0)


class SnakeGameEnv:
    def __init__(self, w=WIDTH, h=HEIGHT):
        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption("Snake")
        self.clock = pygame.time.Clock()
        self.reset()

        self.states = set()
    
    def reset(self):
        self.direction = random.choice([RIGHT,LEFT,DOWN,UP])
        self.head = (self.w // 2, self.h // 2)
        self.snake = [
            self.head[:],
        ]
        self.score = 0
        self.food = None
        self.place_food()
        self.frame_iteration = 0
        self.states = set()

        return self.get_state()
    
    def place_food(self):
        x = random.randint(0, (self.w - CELL_SIZE) // CELL_SIZE) * CELL_SIZE
        y = random.randint(0, (self.h - CELL_SIZE) // CELL_SIZE) * CELL_SIZE
        self.food = (x, y)
        if self.food in self.snake:
            self.place_food()
    
    def distance_to_food(self, pos):
        return (pos[0] - self.food[0])**2 + (pos[1] - self.food[1])**2

    def step(self, action):
        self.frame_iteration += 1
        reward = 0
        done = False
        prev_distance = self.distance_to_food(self.head)

        self.move(action)
        self.snake.insert(0, self.head[:])

        snake_state = tuple(self.snake)
        seen = (snake_state, self.direction) in self.states

        if self.is_collision() or seen:
            done = True
            reward = -50 if self.is_collision() else -10
            return self.get_state(), reward, done, {}
        else:
            self.states.add((snake_state, self.direction))

        if self.head == self.food:
            self.score += 1
            reward = 20 

            if len(self.snake) == 399:
                return self.get_state(), reward, done, {}

            self.place_food()
        else:
            self.snake.pop()
            new_distance = self.distance_to_food(self.head)
            
            max_dist_sq = 4 * (self.w - 1)**2 + (self.h - 1)**2
            distance_reward = (prev_distance - new_distance) / max_dist_sq
            reward += distance_reward

        return self.get_state(), reward, done, {}

    
    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt[0] < 0 or pt[0] >= self.w or pt[1] < 0 or pt[1] >= self.h:
            return True
        if pt in self.snake[1:]:
            return True
        return False
    
    def move(self, action):
        clock_wise = [RIGHT, DOWN, LEFT, UP]
        idx = clock_wise.index(self.direction)
        
        if action == 0:
            new_dir = clock_wise[idx]
        elif action == 1:
            new_dir = clock_wise[(idx + 1) % 4] 
        elif action == 2:
            new_dir = clock_wise[(idx - 1) % 4] 
        else:
            new_dir = clock_wise[idx]
        
        self.direction = new_dir
        x = self.head[0] + self.direction[0] * CELL_SIZE
        y = self.head[1] + self.direction[1] * CELL_SIZE
        self.head = (x, y) 
    

    def get_distance(self, start_pos, direction):
        current = tuple(start_pos)
        distance = -1
        while not (current[0] < 0 or current[0] >= WIDTH or current[1] < 0 or current[1] >= HEIGHT) and not (current in self.snake[1:]):
            current = (current[0] + direction[0] * CELL_SIZE, current[1] + direction[1] * CELL_SIZE)
            distance += 1

        return distance

    def get_tail_direction(self):
        if len(self.snake) < 2:
            return self.direction

        tail = self.snake[-1]
        pre_tail = self.snake[-2]

        if tail[0] < pre_tail[0]:
            return LEFT
        elif tail[0] > pre_tail[0]:
            return RIGHT
        elif tail[1] < pre_tail[1]:
            return UP
        elif tail[1] > pre_tail[1]:
            return DOWN
        else:
            return self.direction

    def get_relative_moves(self):
        dx, dy = self.direction
        straight = (dx, dy)

        if dx == 1:
            left = (0,-1)
            right = (0,1)
        elif dx == -1:
            left = (0,1)
            right = (0,-1)
        elif dy == -1:
            left = (-1,0)
            right = (1,0)
        elif dy == 1:
            left = (1,0)
            right = (-1,0)

        return left, straight, right


    def flood_fill_percentage(self, move_direction):
        head = self.head
        new_head = (head[0] + move_direction[0] * CELL_SIZE,
                    head[1] + move_direction[1] * CELL_SIZE)
        
        if self.is_collision(new_head):
            return 0.0

        new_snake = [new_head] + self.snake[:-1]
        pos_lifetime = {pos: (len(new_snake) - 1 - i) for i, pos in enumerate(new_snake)}
        
        visited = {}
        queue = deque([(new_head, 0)])
        visited[new_head] = 0
        reachable = 0

        while queue:
            current, step = queue.popleft()

            if current in pos_lifetime:
                required_step = pos_lifetime[current]
                if step >= required_step:
                    reachable += 1
            else:
                reachable += 1

            for d in [(CELL_SIZE, 0), (-CELL_SIZE, 0), (0, CELL_SIZE), (0, -CELL_SIZE)]:
                neighbor = (current[0] + d[0], current[1] + d[1])
                
                if neighbor[0] < 0 or neighbor[0] >= WIDTH or neighbor[1] < 0 or neighbor[1] >= HEIGHT:
                    continue

                new_step = step + 1

                if neighbor in pos_lifetime:
                    required = pos_lifetime[neighbor]
                    if new_step < required:
                        continue  

                if neighbor in visited:
                    if visited[neighbor] <= new_step:
                        continue
                else:
                    visited[neighbor] = new_step

                queue.append((neighbor, new_step))

        total_cells = (WIDTH // CELL_SIZE) * (HEIGHT // CELL_SIZE)
        total_free = total_cells - len(new_snake)
        if total_free <= 0:
            return 0.0
        return reachable / total_free


    def get_state(self):
        head = self.head
        directions = {
            'right': (1, 0),
            'left': (-1, 0),
            'up': (0, -1),
            'down': (0, 1),
            'ur': (1, -1),
            'ul': (-1, -1),
            'dr': (1, 1),
            'dl': (-1, 1)
        }
        
        normalization_constant = max(self.w, self.h) / CELL_SIZE
        
        dist_right = self.get_distance(head, directions['right']) / normalization_constant
        dist_left  = self.get_distance(head, directions['left'])  / normalization_constant
        dist_up    = self.get_distance(head, directions['up'])    / normalization_constant
        dist_down  = self.get_distance(head, directions['down'])  / normalization_constant
        dist_ur    = self.get_distance(head, directions['ur'])    / normalization_constant
        dist_ul    = self.get_distance(head, directions['ul'])    / normalization_constant
        dist_dr    = self.get_distance(head, directions['dr'])    / normalization_constant
        dist_dl    = self.get_distance(head, directions['dl'])    / normalization_constant

        distance_features = [dist_right, dist_left, dist_up, dist_down,
                            dist_ur, dist_ul, dist_dr, dist_dl]

        dir_l = int(self.direction == LEFT)
        dir_r = int(self.direction == RIGHT)
        dir_u = int(self.direction == UP)
        dir_d = int(self.direction == DOWN)
        direction_flags = [dir_l, dir_r, dir_u, dir_d]

        tail_direction = self.get_tail_direction()

        dir_l_tail = int(tail_direction == LEFT)
        dir_r_tail = int(tail_direction == RIGHT)
        dir_u_tail = int(tail_direction == UP)
        dir_d_tail = int(tail_direction == DOWN)
        direction_flags_tail = [dir_l_tail, dir_r_tail, dir_u_tail, dir_d_tail]

        food_relative = [
            int(self.food[0] < head[0]), 
            int(self.food[0] > head[0]), 
            int(self.food[1] < head[1]),
            int(self.food[1] > head[1]) 
        ]

        left_move, straight_move, right_move = self.get_relative_moves()

        immediate_collisions = [
            self.is_collision((head[0] + straight_move[0] * CELL_SIZE, head[1] + straight_move[1] * CELL_SIZE)),
            self.is_collision((head[0] + right_move[0] * CELL_SIZE, head[1] + right_move[1] * CELL_SIZE)),
            self.is_collision((head[0] + left_move[0] * CELL_SIZE, head[1] + right_move[1] * CELL_SIZE)),
        ]
        
        flood_straight = self.flood_fill_percentage(straight_move)
        flood_right = self.flood_fill_percentage(right_move)
        flood_left = self.flood_fill_percentage(left_move)

        flood_fill_features = [flood_straight, flood_right, flood_left]

        state = (distance_features + immediate_collisions + food_relative +
                direction_flags + direction_flags_tail + flood_fill_features)
        return np.array(state, dtype=float)

                    
    def render(self):
        self.display.fill(BLACK)
        for pt in self.snake:
            pygame.draw.rect(self.display, GREEN, pygame.Rect(pt[0], pt[1], CELL_SIZE, CELL_SIZE))
        pygame.draw.rect(self.display, RED, pygame.Rect(self.food[0], self.food[1], CELL_SIZE, CELL_SIZE))
        pygame.display.flip()
        self.clock.tick(SPEED)

class DQNAgent:
    def __init__(self, state_size, action_size): 
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000) 
        self.gamma = 0.99
        self.epsilon = 1.0     
        self.epsilon_min = 0.001   
        self.epsilon_decay = 0.99   
        self.learning_rate = 0.001
        self.model = self.build_model()


    def build_model(self):
        input_layer = Input(shape=(state_size,))
        dense = Dense(256, activation='relu')(input_layer)
        dense = Dense(128, activation='relu')(dense)

        value_fc = Dense(64, activation='relu')(dense)
        value = Dense(1, activation='linear')(value_fc)

        adv_fc = Dense(64, activation='relu')(dense)
        advantage = Dense(action_size, activation='linear')(adv_fc)

        def adv_mean_func(x):
            return K.mean(x, axis=1, keepdims=True)

        adv_mean = Lambda(adv_mean_func, output_shape=(1,), name="adv_mean")(advantage)

        q_values = Add()([value, Subtract()([advantage, adv_mean])])

        model = Model(inputs=input_layer, outputs=q_values)
        model.compile(loss='mse', optimizer=Adam(learning_rate=self.learning_rate))

        return model

     
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randint(0, self.action_size - 1)
        act_values = self.model.predict(state.reshape(1, self.state_size), verbose=0)
        return np.argmax(act_values[0])
    
    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)
        states = np.array([exp[0] for exp in minibatch])
        actions = np.array([exp[1] for exp in minibatch])
        rewards = np.array([exp[2] for exp in minibatch])
        next_states = np.array([exp[3] for exp in minibatch])
        dones = np.array([exp[4] for exp in minibatch])

        target = self.model.predict(states, verbose=0)
        target_next = self.model.predict(next_states, verbose=0)

        for i in range(batch_size):
            if dones[i]:
                target[i][actions[i]] = rewards[i]
            else:
                target[i][actions[i]] = rewards[i] + self.gamma * np.amax(target_next[i])
        
        self.model.fit(states, target, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay




def parse_args():
    parser = argparse.ArgumentParser(description="Train a DQN agent to play Snake.")
    parser.add_argument("--episodes", type=int, default=700, help="Number of training episodes.")
    parser.add_argument("--batch-size", type=int, default=256, help="Replay batch size.")
    parser.add_argument("--speed", type=int, default=SPEED, help="Pygame render speed during training.")
    parser.add_argument("--model-out", default="dqn_snake_model.keras", help="Output Keras model path.")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    SPEED = max(1, int(args.speed))
    pygame.init()
    env = SnakeGameEnv()
    state_size = 26
    action_size = 3
    agent = DQNAgent(state_size, action_size)
    episodes = max(1, int(args.episodes))
    batch_size = max(1, int(args.batch_size))
    
    for e in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            agent.remember(state, action, reward, next_state, done)
            state = next_state
        

        print(f"Episode: {e+1}/{episodes}, Score: {env.score}, Total Reward: {total_reward}, Epsilon: {agent.epsilon}")
        agent.replay(batch_size)
    
    agent.model.save(args.model_out)
    print(f"Model saved as {args.model_out}")
    
    pygame.quit() 
