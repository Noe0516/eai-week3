import random
from collections import deque
from Warehouse_env import WarehouseEnv


class GreedyManhattanAgent:
    """
    Optimized greedy Manhattan agent with:
    - valid_action awareness
    - stronger loop detection
    - directional tie-breaking
    - reduced randomness
    """

    DELTAS = {
        "N": (-1, 0),
        "E": (0, 1),
        "S": (1, 0),
        "W": (0, -1),
    }

    def __init__(self, loop_history_size=12, escape_steps=4):
        self.loop_history_size = loop_history_size
        self.escape_steps = escape_steps
        self.position_history = deque(maxlen=loop_history_size)
        self.escape_counter = 0

    def reset(self):
        self.position_history.clear()
        self.escape_counter = 0

    def manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def loop_detected(self, pos):
        # loop if same position appears twice recently
        return self.position_history.count(pos) > 1

    def get_action(self, obs):

        pos = obs["robot_pos"]
        carrying = obs["has_item"]
        pickup = obs["pickup_pos"]
        dropoff = obs["dropoff_pos"]

        valid = obs.get("valid_actions", ["N", "E", "S", "W", "WAIT", "PICK", "DROP"])

        self.position_history.append(pos)

        # Escape mode
        if self.escape_counter > 0:
            self.escape_counter -= 1
            moves = [a for a in valid if a in self.DELTAS]
            return random.choice(moves)

        # Detect loop
        if self.loop_detected(pos):
            self.escape_counter = self.escape_steps
            moves = [a for a in valid if a in self.DELTAS]
            return random.choice(moves)

        # PICK / DROP
        if not carrying and pos == pickup and "PICK" in valid:
            return "PICK"

        if carrying and pos == dropoff and "DROP" in valid:
            return "DROP"

        # Select goal
        goal = dropoff if carrying else pickup

        if goal is None:
            return "WAIT"

        current_dist = self.manhattan(pos, goal)

        candidates = []

        for action in valid:
            if action not in self.DELTAS:
                continue

            dr, dc = self.DELTAS[action]
            nxt = (pos[0] + dr, pos[1] + dc)
            d = self.manhattan(nxt, goal)

            candidates.append((d, action))

        if not candidates:
            return "WAIT"

        # Sort by distance
        candidates.sort(key=lambda x: x[0])

        best_dist = candidates[0][0]

        # Take all equally-good actions
        best_actions = [a for d, a in candidates if d == best_dist]

        # Prefer improvement
        if best_dist < current_dist:
            return random.choice(best_actions)

        # Otherwise choose least-bad (not random wandering)
        return random.choice(best_actions)


def main():
    from Warehouse_viz import replay_animation

    env = WarehouseEnv()
    agent = GreedyManhattanAgent()

    obs = env.reset()
    agent.reset()

    frames = []
    metrics = {"rewards": [], "battery": [], "dist_pickup": [], "dist_dropoff": []}

    total_reward = 0
    step = 0

    while True:
        frames.append(env.render_grid())

        action = agent.get_action(obs)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        metrics["rewards"].append(reward)
        metrics["battery"].append(obs["battery"])

        if obs["pickup_pos"]:
            metrics["dist_pickup"].append(
                agent.manhattan(obs["robot_pos"], obs["pickup_pos"])
            )

        if obs["dropoff_pos"]:
            metrics["dist_dropoff"].append(
                agent.manhattan(obs["robot_pos"], obs["dropoff_pos"])
            )

        step += 1
        print(
            f"Step {step}: Action={action}, Reward={reward:.2f}, "
            f"Total={total_reward:.2f}, Battery={obs['battery']}, "
            f"Has Item={obs['has_item']}"
        )

        if terminated or truncated:
            break

    print(f"\nEpisode finished: Total Reward={total_reward:.2f}, Steps={step}")
    replay_animation(frames, metrics, interval_ms=150, speed=1.0)


if __name__ == "__main__":
    main()
