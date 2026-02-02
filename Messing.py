"""
Warehouse Visualization Script
Run this to see the agent in action with animated visualization.
"""

import sys
import os

# Add the directory containing the warehouse modules to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from warehouse_env import WarehouseEnv
from warehouse_agent import WarehouseAgent, run_episode

def visualize_episode(randomize=False, save_frames=False):
    """
    Run and visualize a warehouse episode.
    
    Args:
        randomize: If True, randomize pickup/dropoff locations
        save_frames: If True, save frames to SVG files
    """
    print("=" * 70)
    print("WAREHOUSE ROBOT VISUALIZATION")
    print("=" * 70)
    print()
    
    # Create environment and agent
    env = WarehouseEnv()
    agent = WarehouseAgent(loop_detection_size=5)
    
    # Reset environment
    env.reset(randomize=randomize)
    
    print("Initial warehouse state:")
    print(env.render_with_legend())
    print()
    print("Running episode...")
    print()
    
    # Run episode with frame collection
    result = run_episode(
        env, 
        agent, 
        verbose=True, 
        collect_frames=True
    )
    
    print()
    print("=" * 70)
    print("EPISODE RESULTS")
    print("=" * 70)
    print(f"Success: {result['success']}")
    print(f"Total Reward: {result['total_reward']:.2f}")
    print(f"Steps Taken: {result['steps']}")
    print(f"Frames Captured: {len(result['frames'])}")
    print()
    
    # Try to display animation
    try:
        from visualization import replay_animation
        
        print("Launching animation window...")
        print()
        print("CONTROLS:")
        print("  SPACE - Pause/Resume animation")
        print("  LEFT/RIGHT - Step backward/forward when paused")
        print()
        
        replay_animation(
            result['frames'],
            metrics=result['metrics'],
            interval_ms=200,
            speed=1.0
        )
        
    except ImportError as e:
        print("Could not display animation (matplotlib not available)")
        print(f"Error: {e}")
        print()
        print("Install matplotlib to see animations:")
        print("  pip install matplotlib")
        print()
        
        # Offer to save frames instead
        if save_frames:
            try:
                from visualization import save_frames_to_svg
                output_dir = "warehouse_frames"
                print(f"Saving frames to {output_dir}/...")
                save_frames_to_svg(result['frames'], output_dir)
                print(f"Frames saved! Check the {output_dir}/ directory.")
            except Exception as e:
                print(f"Could not save frames: {e}")
    
    except Exception as e:
        print(f"Animation error: {e}")
        import traceback
        traceback.print_exc()


def compare_agents():
    """Compare different agent configurations."""
    print("=" * 70)
    print("AGENT CONFIGURATION COMPARISON")
    print("=" * 70)
    print()
    
    env = WarehouseEnv()
    
    configs = [
        ("Loop Size 3", 3),
        ("Loop Size 5", 5),
        ("Loop Size 10", 10),
    ]
    
    print(f"{'Configuration':<20} {'Success Rate':<15} {'Avg Steps':<12} {'Avg Reward':<12}")
    print("-" * 70)
    
    for name, loop_size in configs:
        agent = WarehouseAgent(loop_detection_size=loop_size)
        
        successes = 0
        total_steps = 0
        total_reward = 0.0
        num_episodes = 10
        
        for _ in range(num_episodes):
            env.reset(randomize=True)
            result = run_episode(env, agent, verbose=False, collect_frames=False)
            
            if result['success']:
                successes += 1
            total_steps += result['steps']
            total_reward += result['total_reward']
        
        success_rate = successes / num_episodes
        avg_steps = total_steps / num_episodes
        avg_reward = total_reward / num_episodes
        
        print(f"{name:<20} {success_rate*100:>6.1f}%        {avg_steps:>7.1f}     {avg_reward:>9.2f}")
    
    print()


def step_by_step_episode():
    """Run episode with step-by-step user control."""
    print("=" * 70)
    print("STEP-BY-STEP EPISODE")
    print("=" * 70)
    print()
    
    env = WarehouseEnv()
    agent = WarehouseAgent()
    
    observation = env.reset()
    agent.reset()
    
    step = 0
    terminated = False
    truncated = False
    total_reward = 0.0
    
    print("Initial state:")
    print(env.render_with_legend())
    print()
    
    while not (terminated or truncated):
        print(f"\nStep {step + 1}")
        print("-" * 40)
        
        # Show observation details
        print(f"Robot Position: {observation['robot_pos']}")
        print(f"Has Item: {observation['has_item']}")
        print(f"Battery: {observation['battery']}")
        print(f"Pickup at: {observation['pickup_pos']}")
        print(f"Dropoff at: {observation['dropoff_pos']}")
        
        # Get agent's action
        action = agent.select_action(observation)
        print(f"\nAgent chose action: {action}")
        
        # Ask user to continue
        response = input("Press Enter to execute action (or 'q' to quit): ")
        if response.lower() == 'q':
            break
        
        # Execute action
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        
        print(f"\nReward: {reward:.2f}")
        print(f"Total Reward: {total_reward:.2f}")
        
        # Show new state
        print("\nNew state:")
        print(env.render())
        
        if info.get("invalid_action"):
            print("\n[WARNING] Invalid action!")
        
        if terminated:
            print("\n[SUCCESS] Episode completed!")
        elif truncated:
            print("\n[TRUNCATED] Episode ended (max steps or battery depleted)")
    
    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Total Steps: {step}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Success: {terminated}")
    print()


def main():
    """Main menu."""
    print("\n" + "=" * 70)
    print("WAREHOUSE ROBOT VISUALIZATION MENU")
    print("=" * 70)
    print()
    print("Select an option:")
    print("  1. Run single episode with animation")
    print("  2. Run randomized episode with animation")
    print("  3. Compare agent configurations")
    print("  4. Step-by-step episode (interactive)")
    print("  5. Run all demos")
    print("  q. Quit")
    print()
    
    choice = input("Enter choice (1-5 or q): ").strip()
    print()
    
    if choice == '1':
        visualize_episode(randomize=False)
    elif choice == '2':
        visualize_episode(randomize=True)
    elif choice == '3':
        compare_agents()
    elif choice == '4':
        step_by_step_episode()
    elif choice == '5':
        visualize_episode(randomize=False)
        compare_agents()
        print("\nWould you like to try the step-by-step mode? (y/n): ", end='')
        if input().strip().lower() == 'y':
            step_by_step_episode()
    elif choice.lower() == 'q':
        print("Goodbye!")
    else:
        print("Invalid choice. Please run again and select 1-5 or q.")


if __name__ == "__main__":
    main()

    