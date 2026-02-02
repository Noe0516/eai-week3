import numpy as np
import matplotlib.pyplot as plt

from Warehouse_env import WarehouseEnv
from warehouse_agent_reflex import WarehouseAgentReflex
from Warehouse_agent_greedy import GreedyManhattanAgent
from run_episode import run_episode

NUM_EPISODES = 50


def run_agent(agent_class, label, num_episodes=NUM_EPISODES):
    """
    Run multiple episodes with the given agent class and collect statistics.
    """
    # Create environment once - consistent config across episodes
    env = WarehouseEnv(max_steps=600)  # explicit integer value - avoids any type confusion
    
    stats = {
        'success': [],
        'steps':   [],
        'battery': [],
        'reward':  [],
    }

    print(f"Running {label} agent... ", end="", flush=True)

    for i in range(num_episodes):
        agent = agent_class()
        result = run_episode(env, agent)

        success = 1 if result.get('terminated', False) else 0
        stats['success'].append(success)
        stats['steps'].append(result.get('steps', 0))
        stats['battery'].append(result.get('battery', 0))
        stats['reward'].append(result.get('total_reward', 0))

        if (i + 1) % 10 == 0:
            print(f"{i+1}", end=" ", flush=True)

    print("done.")
    return stats






def analyze_stats(stats):
    """Compute summary statistics, focusing on successful episodes for steps."""
    success_arr = np.array(stats['success'])
    steps_arr   = np.array(stats['steps'])

    success_rate = success_arr.mean() if len(success_arr) > 0 else 0.0
    successful_mask = success_arr == 1
    successful_steps = steps_arr[successful_mask]

    if len(successful_steps) > 0:
        mean_steps   = successful_steps.mean()
        median_steps = np.median(successful_steps)
    else:
        mean_steps = median_steps = float('nan')

    return {
        'success_rate':   success_rate,
        'mean_steps':     mean_steps,
        'median_steps':   median_steps,
        'num_success':    int(successful_steps.size),
        'num_episodes':   len(stats['success']),
    }






def plot_comparison(stats_dict):
    labels = list(stats_dict.keys())
    analyses = {lbl: analyze_stats(stats_dict[lbl]) for lbl in labels}

    success_rates = [analyses[label]['success_rate'] for label in labels]
    
    steps_data = [
        np.array(stats_dict[label]['steps'])[np.array(stats_dict[label]['success']) == 1]
        for label in labels
    ]
    
    battery_data = [stats_dict[label]['battery'] for label in labels]

    # ... rest of the function (fig, axs, plotting code) ...

    fig, axs = plt.subplots(1, 3, figsize=(16, 5.5))

    # Success rate bar
    bars = axs[0].bar(labels, [100 * s for s in success_rates],
                      color=['#4e79a7', '#f28e2b'], width=0.6)
    axs[0].set_ylabel('Success Rate (%)')
    axs[0].set_title('Success Rate')
    axs[0].set_ylim(0, 110)

    for bar, lbl in zip(bars, labels):
        height = bar.get_height()
        a = analyses[lbl]
        axs[0].text(bar.get_x() + bar.get_width()/2, height + 3,
                    f'{100*a["success_rate"]:.1f}%\n({a["num_success"]}/{a["num_episodes"]})',
                    ha='center', va='bottom', fontsize=10)

    # Boxplot - steps in successful episodes
    axs[1].boxplot(steps_data, tick_labels=labels, patch_artist=True,
                   boxprops=dict(facecolor='#e0e0ff', alpha=0.7),
                   medianprops=dict(color='darkred'))
    axs[1].set_ylabel('Steps')
    axs[1].set_title('Episode Lengths\n(successful only)')

    # Histogram - final battery
    axs[2].hist(battery_data, bins=12, label=labels, alpha=0.75, edgecolor='black')
    axs[2].set_xlabel('Final Battery Level')
    axs[2].set_ylabel('Count')
    axs[2].set_title('Final Battery Distribution')
    axs[2].legend()

    plt.tight_layout()
    plt.show()


# ────────────────────────────────────────────────────────────────
# Main execution
# ────────────────────────────────────────────────────────────────

print(f"Comparing agents over {NUM_EPISODES} episodes each...\n")

print("→ Reflex agent")
reflex_stats = run_agent(WarehouseAgentReflex, 'Reflex')

print("\n→ Greedy (Manhattan) agent")
greedy_stats = run_agent(GreedyManhattanAgent, 'Greedy')

stats_dict = {
    'Reflex': reflex_stats,
    'Greedy': greedy_stats,
}

# Summary table
print("\n" + "═" * 65)
print(f"{'Agent':<12}  {'Success':<12}  {'Mean steps':<14}  {'Median steps':<14}")
print("─" * 65)

for label, stats in stats_dict.items():
    a = analyze_stats(stats)
    mean_str   = f"{a['mean_steps']:.1f}"   if not np.isnan(a['mean_steps'])   else "—"
    median_str = f"{a['median_steps']:.1f}" if not np.isnan(a['median_steps']) else "—"
    print(f"{label:<12}  {a['success_rate']*100:>6.1f}%      {mean_str:>11}      {median_str:>11}")

print("═" * 65 + "\n")

plot_comparison(stats_dict)

print("Comparison complete.")


