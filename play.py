import argparse
from pathlib import Path

import pygame
import random
import sys
from tensorflow.keras.models import load_model
import numpy as np
import tensorflow.keras.backend as K
from tensorflow.keras import config
config.enable_unsafe_deserialization()
from collections import deque

def adv_mean_func(x):
    return K.mean(x, axis=1, keepdims=True)

pygame.init()

WIDTH, HEIGHT = 400, 400
CELL_SIZE = 20
FPS = 100

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED   = (255, 0, 0)
BLACK = (0, 0, 0)

UP    = (0, -1)
DOWN  = (0, 1)
LEFT  = (-1, 0)
RIGHT = (1, 0)


screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()

class Snake:
    def __init__(self):
        self.positions = [(WIDTH // 2, HEIGHT // 2)]
        self.direction = random.choice([UP, DOWN, RIGHT, LEFT])
        self.length = 1

    def get_head_position(self):
        return self.positions[0]

    def turn(self, dir):
        if self.length > 1 and (dir[0] * -1, dir[1] * -1) == self.direction:
            return
        else:
            self.direction = dir

    def move(self):
        cur = self.get_head_position()
        x, y = self.direction
        new_pos = ((cur[0] + x * CELL_SIZE), (cur[1] + y * CELL_SIZE))   

        if self.is_collision(new_pos):
            self.reset()
        else:
            self.positions.insert(0, new_pos)
            if len(self.positions) > self.length:
                self.positions.pop()

    def reset(self):
        self.positions = [(WIDTH // 2, HEIGHT // 2)]
        self.direction = random.choice([UP, DOWN, RIGHT, LEFT])
        self.length = 1

    def draw(self, surface):
        for p in self.positions:
            pygame.draw.rect(surface, GREEN, (p[0], p[1], CELL_SIZE, CELL_SIZE))

    def is_collision(self, pt=None):
        if pt[0] < 0 or pt[0] >= WIDTH or pt[1] < 0 or pt[1] >= HEIGHT:
            return True
        if pt in self.positions[1:]:
            return True
        return False


    def get_distance(self, start_pos, direction):
        current = tuple(start_pos)
        distance = -1
        while not (current[0] < 0 or current[0] >= WIDTH or current[1] < 0 or current[1] >= HEIGHT) and not (current in self.positions[1:]):
            current = (current[0] + direction[0] * CELL_SIZE, current[1] + direction[1] * CELL_SIZE)
            distance += 1

        return distance

    def get_tail_direction(self):
        if len(self.positions) < 2:
            return self.direction

        tail = self.positions[-1]
        pre_tail = self.positions[-2]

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
        head = self.get_head_position()
        new_head = (head[0] + move_direction[0] * CELL_SIZE,
                    head[1] + move_direction[1] * CELL_SIZE)
        
        if self.is_collision(new_head):
            return 0.0

        new_snake = [new_head] + self.positions[:-1]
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

    def get_state(self, food):
        head = self.get_head_position()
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
        
        normalization_constant = max(WIDTH, HEIGHT) / CELL_SIZE
        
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
            int(food.position[0] < head[0]), 
            int(food.position[0] > head[0]), 
            int(food.position[1] < head[1]),
            int(food.position[1] > head[1]) 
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


class Food:
    def __init__(self, snake):
        self.position = (0, 0)
        self.randomize_position(snake)

    def randomize_position(self, snake):
        self.position = (
            random.randint(0, (WIDTH - CELL_SIZE) // CELL_SIZE) * CELL_SIZE,
            random.randint(0, (HEIGHT - CELL_SIZE) // CELL_SIZE) * CELL_SIZE
        )

        while self.position in snake.positions:
            self.position = (
            random.randint(0, (WIDTH - CELL_SIZE) // CELL_SIZE) * CELL_SIZE,
            random.randint(0, (HEIGHT - CELL_SIZE) // CELL_SIZE) * CELL_SIZE
            )

    def draw(self, surface):
        pygame.draw.rect(surface, RED, (self.position[0], self.position[1], CELL_SIZE, CELL_SIZE))

def game_loop(model):
    snake = Snake()
    food = Food(snake)

    ai_controlled = True

    while True:
        clock.tick(FPS)
        state = snake.get_state(food) 

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if not ai_controlled:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        snake.turn((0, -CELL_SIZE))
                    elif event.key == pygame.K_DOWN:
                        snake.turn((0, CELL_SIZE))
                    elif event.key == pygame.K_LEFT:
                        snake.turn((-CELL_SIZE, 0))
                    elif event.key == pygame.K_RIGHT:
                        snake.turn((CELL_SIZE, 0))

        if ai_controlled:
            state = np.array(state).reshape(1, -1)  

            q_values = model.predict(state, verbose=0)
            action = np.argmax(q_values[0]) 

            clock_wise = [RIGHT, DOWN, LEFT, UP]
            idx = clock_wise.index(snake.direction)  

            if action == 0:
                new_dir = clock_wise[idx]
            elif action == 1:  
                new_dir = clock_wise[(idx + 1) % 4]
            elif action == 2: 
                new_dir = clock_wise[(idx - 1) % 4]
            else:
                new_dir = clock_wise[idx] 

            snake.turn(new_dir)

        snake.move()

        if snake.get_head_position() == food.position:
            snake.length += 1
            food.randomize_position(snake)

        screen.fill(BLACK)
        snake.draw(screen)
        food.draw(screen)
        pygame.display.update()

def parse_args():
    parser = argparse.ArgumentParser(description="Run a trained DQN Snake model.")
    parser.add_argument("--model", default="dqn_snake_model.keras", help="Path to a trained Keras model.")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}", file=sys.stderr)
        print("Train one first with: python train.py", file=sys.stderr)
        raise SystemExit(1)
    model = load_model(model_path, custom_objects={"adv_mean_func": adv_mean_func})
    game_loop(model)
