"""Train or play a tabular Q-learning agent on the Snake environment."""

import argparse
import csv
import json
import random
from itertools import count
from math import inf
from pathlib import Path

from game import SnakeGame


WIDTH, HEIGHT = 5, 5
TIME_OUT = 50
REWARDS = {"move": -0.01, "food": 10.0, "death": -10.0, "win": 20.0}
SEED = 42
TRAIN_STEPS = 2_000_000
LEARNING_RATE = 0.01
GAMMA = 0.99
EXPLORATION_START = 0.5
EXPLORATION_MIN = 0.15
EPSILON_DECAY_SCALE = 0.4
EPISODE_CSV = Path("QL_episodes.csv")
MODEL_PATH = Path("q_table.json")
Q_INITIAL = 5.0
EMPTY_VALUES = (Q_INITIAL,) * 3


def make_env(render_mode):
    return SnakeGame(WIDTH, HEIGHT, render_mode=render_mode,
                     time_out=TIME_OUT, rewards=REWARDS)


def encode(obs):
    snake = [tuple(cell) for cell in obs["snake"].reshape(-1, 2).tolist()
             if cell[0] >= 0]
    x, y = snake[0]
    dx, dy = obs["direction"].tolist()
    fx, fy = obs["food"].tolist()
    body = snake[:-1]

    def danger(mx, my):
        nx, ny = x + mx, y + my
        return (not (0 <= nx < WIDTH and 0 <= ny < HEIGHT)
                or (nx, ny) in body)

    forward = (fx - x) * dx + (fy - y) * dy
    right = (fy - y) * dx - (fx - x) * dy
    features = (danger(dx, dy), danger(-dy, dx), danger(dy, -dx),
                forward > 0, forward < 0, right > 0, right < 0)
    # shortcut: local danger and food direction alias some board layouts;
    # add body or distance features if longer snakes need better planning.
    return "".join(str(int(feature)) for feature in features)


def choose(q_table, state, rng, epsilon=0.0):
    values = q_table.get(state, EMPTY_VALUES)
    if epsilon and rng.random() < epsilon:
        return rng.randrange(len(EMPTY_VALUES))
    best = max(values)
    return rng.choice([action for action, value in enumerate(values) if value == best])


def update(q_table, state, action, reward, next_state):
    values = q_table.setdefault(state, list(EMPTY_VALUES))
    future = 0.0 if next_state is None else max(q_table.get(next_state, EMPTY_VALUES))
    values[action] += LEARNING_RATE * (reward + GAMMA * future - values[action])


def play_episode(env, q_table, seed):
    import pygame

    rng = random.Random(seed)
    clock = pygame.time.Clock()

    obs, _ = env.reset(seed=seed)
    while not env.window_closed:
        action = choose(q_table, encode(obs), rng)
        obs, _, terminated, truncated, info = env.step(action)
        clock.tick(15)
        if env.window_closed:
            return None
        if terminated or truncated:
            return info
    return None


def train():
    rng = random.Random(SEED)
    q_table = {}
    episodes = []

    with make_env(None) as env:
        obs, _ = env.reset(seed=SEED)
        state = encode(obs)

        for step in range(1, TRAIN_STEPS + 1):
            epsilon = max(EXPLORATION_MIN, EXPLORATION_START -
                          (step - 1) / (EPSILON_DECAY_SCALE * TRAIN_STEPS))
            action = choose(q_table, state, rng, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = None if terminated else encode(obs)
            update(q_table, state, action, reward, next_state)

            if terminated or truncated:
                episodes.append((len(episodes) + 1, step, info["score"]))
                obs, _ = env.reset()
                state = encode(obs)
            else:
                state = next_state

            if step % 100_000 == 0 or step == TRAIN_STEPS:
                print(f"{step:>9} steps | completed episodes {len(episodes)}", flush=True)

    with EPISODE_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("episode", "training_steps", "score"))
        writer.writerows(episodes)
    MODEL_PATH.write_text(json.dumps(q_table, sort_keys=True), encoding="utf-8")
    print(f"Saved: {EPISODE_CSV}")
    print(f"Saved: {MODEL_PATH}")


def load_q_table():
    table = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if not isinstance(table, dict) or not table:
        raise ValueError("expected a non-empty object of Q-values")
    for state, values in table.items():
        if len(state) != 7 or set(state) - {"0", "1"}:
            raise ValueError(f"invalid state key {state!r}")
        if (not isinstance(values, list) or len(values) != len(EMPTY_VALUES)
                or any(type(value) not in (int, float) or not -inf < value < inf
                       for value in values)):
            raise ValueError(f"state {state!r} must have three finite numeric Q-values")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "play"))
    args = parser.parse_args()

    if args.command == "train":
        train()
        return

    try:
        q_table = load_q_table()
    except (OSError, ValueError) as error:
        parser.error(f"could not load Q-table: {error}")

    with make_env("human") as env:
        for episode in count():
            info = play_episode(env, q_table, SEED + episode)
            if info is None:
                break
            print(f'Episode {episode + 1} | score {info["score"]} | {info["reason"]}')


if __name__ == "__main__":
    main()
