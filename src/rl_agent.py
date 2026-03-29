"""
rl_agent.py
RL Component: Q-learning threshold-tuning agent.

Problem: a trained classifier outputs a softmax confidence score in [0, 1].
The default threshold is 0.5. But false positives (real news flagged as fake)
and false negatives (fake news passed as real) have different costs.

This agent learns an *adaptive threshold* per confidence bucket:
  - State  : confidence bucket (0–9, quantized from model output)
  - Action : {lower_threshold, keep, raise_threshold}  → {-0.05, 0, +0.05}
  - Reward : weighted F1 gain = +1 correct, -FP_COST for false positive,
             -FN_COST for false negative
  - Policy : epsilon-greedy Q-learning

After training, the agent selects a threshold per-sample based on the model's
confidence bucket, reducing the overall cost compared to a fixed 0.5 threshold.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt


# ── Reward shaping ────────────────────────────────────────────────────────────
# False positives (real news flagged fake) are more costly in our setting:
# they risk censoring legitimate journalism.
FP_COST = 2.0   # penalize false positives more heavily
FN_COST = 1.0   # false negatives still bad, but less costly than FP


# ── Environment ───────────────────────────────────────────────────────────────

class ThresholdEnv:
    """
    Simulates the threshold-tuning environment.

    Each episode = one pass over the validation set.
    The agent adjusts a per-bucket threshold; total reward = weighted accuracy.
    """

    N_BUCKETS  = 10       # discretize confidence into 10 buckets
    N_ACTIONS  = 3        # 0=lower, 1=keep, 2=raise
    STEP_SIZE  = 0.05     # threshold adjustment per action

    def __init__(self, probs: np.ndarray, labels: np.ndarray):
        """
        Args:
            probs  : (N,) float array — model's P(real) for each sample
            labels : (N,) int array   — ground-truth (0=fake, 1=real)
        """
        self.probs  = probs
        self.labels = labels
        self.n      = len(probs)
        # Per-bucket thresholds — start at 0.5 for all buckets
        self.thresholds = np.full(self.N_BUCKETS, 0.5)

    def _bucket(self, prob: float) -> int:
        """Map confidence score to bucket index 0–9."""
        return min(int(prob * self.N_BUCKETS), self.N_BUCKETS - 1)

    def step(self, bucket: int, action: int) -> float:
        """
        Apply action to the given bucket's threshold.
        Evaluate on ALL samples in that bucket → return mean reward.
        """
        delta = (action - 1) * self.STEP_SIZE   # -0.05, 0, +0.05
        new_thresh = np.clip(self.thresholds[bucket] + delta, 0.05, 0.95)
        self.thresholds[bucket] = new_thresh

        # Evaluate only on samples in this bucket
        mask = (self.probs // (1 / self.N_BUCKETS)).astype(int)
        mask = np.clip(mask, 0, self.N_BUCKETS - 1)
        idx  = np.where(mask == bucket)[0]

        if len(idx) == 0:
            return 0.0

        preds  = (self.probs[idx] >= new_thresh).astype(int)
        truths = self.labels[idx]

        rewards = np.zeros(len(idx))
        tp      = (preds == 1) & (truths == 1)
        tn      = (preds == 0) & (truths == 0)
        fp      = (preds == 1) & (truths == 0)   # real flagged as fake
        fn      = (preds == 0) & (truths == 1)   # fake passed as real

        rewards[tp] = +1.0
        rewards[tn] = +1.0
        rewards[fp] = -FP_COST
        rewards[fn] = -FN_COST

        return float(rewards.mean())

    def evaluate(self) -> dict:
        """Evaluate the full validation set using current per-bucket thresholds."""
        bucket_idx = np.clip(
            (self.probs // (1 / self.N_BUCKETS)).astype(int),
            0, self.N_BUCKETS - 1
        )
        thresholds_per_sample = self.thresholds[bucket_idx]
        preds  = (self.probs >= thresholds_per_sample).astype(int)
        truths = self.labels

        tp = np.sum((preds == 1) & (truths == 1))
        tn = np.sum((preds == 0) & (truths == 0))
        fp = np.sum((preds == 1) & (truths == 0))
        fn = np.sum((preds == 0) & (truths == 1))

        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        accuracy  = (tp + tn) / len(truths)

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        }


# ── Q-learning agent ──────────────────────────────────────────────────────────

class ThresholdAgent:
    """
    Q-learning agent that learns per-bucket decision thresholds.

    State  : confidence bucket (0–9)
    Action : {0=lower, 1=keep, 2=raise}
    Q-table: (N_BUCKETS, N_ACTIONS)
    """

    def __init__(
        self,
        n_states:  int   = 10,
        n_actions: int   = 3,
        lr:        float = 0.1,
        gamma:     float = 0.9,
        epsilon:   float = 1.0,
        eps_decay: float = 0.995,
        eps_min:   float = 0.05,
    ):
        self.n_states  = n_states
        self.n_actions = n_actions
        self.lr        = lr
        self.gamma     = gamma
        self.epsilon   = epsilon
        self.eps_decay = eps_decay
        self.eps_min   = eps_min

        # Initialize Q-table — keep action (1) slightly preferred at start
        self.Q = np.zeros((n_states, n_actions))
        self.Q[:, 1] = 0.01   # tiny bias toward "keep"

        self.rewards_history: list = []

    def act(self, state: int) -> int:
        """Epsilon-greedy policy."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, state: int, action: int, reward: float, next_state: int):
        """Standard Q-learning update."""
        best_next = np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next
        td_error  = td_target - self.Q[state, action]
        self.Q[state, action] += self.lr * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


# ── Training loop ─────────────────────────────────────────────────────────────

def train_agent(
    probs:    np.ndarray,
    labels:   np.ndarray,
    episodes: int = 300,
    save_dir: str = "experiments/results",
) -> tuple:
    """
    Train the Q-learning threshold agent.

    Args:
        probs    : (N,) model output probabilities P(real)
        labels   : (N,) ground-truth labels
        episodes : number of training episodes
        save_dir : directory to save Q-table and learning curves

    Returns:
        agent, env — trained agent + final environment state
    """
    os.makedirs(save_dir, exist_ok=True)

    env   = ThresholdEnv(probs, labels)
    agent = ThresholdAgent()

    episode_rewards = []
    episode_f1      = []

    # Baseline: fixed 0.5 threshold
    baseline = env.evaluate()
    print(f"\n[RL] Baseline (threshold=0.5): F1={baseline['f1']:.4f}  "
          f"Accuracy={baseline['accuracy']:.4f}  FP={baseline['fp']}")

    for ep in range(episodes):
        total_reward = 0.0

        # One episode = visit every bucket once in random order
        bucket_order = np.random.permutation(env.N_BUCKETS)
        for bucket in bucket_order:
            action      = agent.act(bucket)
            reward      = env.step(bucket, action)
            next_bucket = np.random.randint(env.N_BUCKETS)  # random next state
            agent.update(bucket, action, reward, next_bucket)
            total_reward += reward

        agent.decay_epsilon()
        metrics = env.evaluate()
        episode_rewards.append(total_reward)
        episode_f1.append(metrics["f1"])

        if (ep + 1) % 50 == 0:
            print(f"[RL] Ep {ep+1:4d}/{episodes}  "
                  f"ε={agent.epsilon:.3f}  "
                  f"F1={metrics['f1']:.4f}  "
                  f"FP={metrics['fp']}  "
                  f"reward={total_reward:.3f}")

    final = env.evaluate()
    print(f"\n[RL] Final (RL threshold): F1={final['f1']:.4f}  "
          f"Accuracy={final['accuracy']:.4f}  FP={final['fp']}")
    print(f"[RL] F1 improvement: {final['f1'] - baseline['f1']:+.4f}")
    print(f"[RL] FP reduction:   {baseline['fp'] - final['fp']:+d}")

    # Save artefacts
    np.save(os.path.join(save_dir, "q_table.npy"), agent.Q)
    with open(os.path.join(save_dir, "rl_thresholds.json"), "w") as f:
        json.dump({
            "thresholds": env.thresholds.tolist(),
            "baseline":   baseline,
            "final":      final,
        }, f, indent=2)

    _plot_learning_curves(episode_rewards, episode_f1, save_dir)

    return agent, env


def _plot_learning_curves(rewards, f1_scores, save_dir):
    """Save learning curve plots to experiments/results/."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(rewards, color="#534AB7", alpha=0.7, linewidth=0.8)
    axes[0].set_title("Episode reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total reward")

    axes[1].plot(f1_scores, color="#0F6E56", alpha=0.7, linewidth=0.8)
    axes[1].axhline(y=f1_scores[0], linestyle="--", color="#D85A30",
                    alpha=0.6, label="Baseline F1")
    axes[1].set_title("F1 score vs episodes")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "rl_learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[RL] Learning curves saved → {path}")


def load_agent(save_dir: str = "experiments/results") -> ThresholdAgent:
    """Load a previously trained Q-table into a ThresholdAgent."""
    agent = ThresholdAgent()
    agent.Q = np.load(os.path.join(save_dir, "q_table.npy"))
    agent.epsilon = 0.0   # pure exploitation
    return agent


def predict_with_rl(
    probs: np.ndarray,
    agent: ThresholdAgent,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Apply RL-tuned thresholds to a set of probability scores.

    Args:
        probs      : (N,) model probabilities
        agent      : trained ThresholdAgent
        thresholds : (N_BUCKETS,) learned thresholds from env.thresholds
    Returns:
        preds      : (N,) binary predictions
    """
    N_BUCKETS  = agent.n_states
    bucket_idx = np.clip(
        (probs // (1 / N_BUCKETS)).astype(int), 0, N_BUCKETS - 1
    )
    thresh_per_sample = thresholds[bucket_idx]
    return (probs >= thresh_per_sample).astype(int)


if __name__ == "__main__":
    # Smoke test with random probabilities
    np.random.seed(42)
    fake_probs  = np.random.beta(2, 5, 500)                 # skewed low (fake)
    real_probs  = np.random.beta(5, 2, 500)                 # skewed high (real)
    probs  = np.concatenate([fake_probs, real_probs])
    labels = np.array([0] * 500 + [1] * 500)

    agent, env = train_agent(probs, labels, episodes=200)
    print("\n[RL] Learned thresholds per confidence bucket:")
    for i, t in enumerate(env.thresholds):
        print(f"  Bucket {i} ({i*10}–{(i+1)*10}% conf): threshold = {t:.3f}")
