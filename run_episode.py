"""
Reusable single-episode runner for warehouse agent comparison.
Uses the environment and agent passed from outside.
Minimal version optimized for batch evaluation.
"""

def run_episode(env, agent, verbose=False):
    """
    Run one full episode using the provided environment and agent.

    Args:
        env:     WarehouseEnv instance (already created)
        agent:   Agent instance with .get_action(obs) method
        verbose: If True, print step-by-step progress (for debugging only)

    Returns:
        dict with keys: 'total_reward', 'steps', 'battery', 'terminated'
    """
    # Reset environment (randomize start/goals each episode)
    obs = env.reset(randomize=True)

    # Reset agent if it has such a method (safe even if not present)
    if hasattr(agent, 'reset'):
        agent.reset()

    total_reward = 0.0
    steps = 0

    if verbose:
        print("=" * 70)
        print("WAREHOUSE EPISODE STARTED")
        print("=" * 70)
        print(f"Initial position: {obs['robot_pos']}")
        print(f"Pickup location: {obs['pickup_pos']}")
        print(f"Dropoff location: {obs['dropoff_pos']}")
        print(f"Initial battery: {obs['battery']}")
        print("-" * 70)

    while True:
        action = agent.get_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        if verbose:
            status = "ITEM" if obs["has_item"] else "EMPTY"
            print(
                f"Step {steps:3d} | Action: {action:5s} | "
                f"Pos: {str(obs['robot_pos']):10s} | "
                f"Status: {status:5s} | "
                f"Reward: {reward:6.2f} | "
                f"Total: {total_reward:7.2f} | "
                f"Battery: {obs['battery']:3d}"
            )

        if terminated:
            if verbose:
                print("-" * 70)
                print(f"✓ TASK COMPLETED! Delivered at {obs['robot_pos']}")
                print("=" * 70)
            break

        if truncated:
            if verbose:
                print("-" * 70)
                print("✗ Episode truncated (battery depleted or max steps reached)")
                print("=" * 70)
            break

    if verbose:
        print(f"Final battery: {obs['battery']}")
        print(f"Steps taken:   {steps}")
        print(f"Success:       {terminated}")
        print("=" * 70)

    return {
        'total_reward': total_reward,
        'steps':        steps,
        'battery':      obs.get('battery', 0),
        'terminated':   terminated,
    }