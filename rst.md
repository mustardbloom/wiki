cat > demo_results.md <<'EOF'
# Demo Results

## Baseline Answer (session: demo:reward_shaping)

Consider leveraging GRPO (Group Relative Policy Optimization) for reward shaping in your agentic RL task, as discussed in the paper "DeepSeek-R1: Incentivizing Reasoning via RL". This approach is beneficial for sparse rewards by using group-relative rewards as advantages, which can help capture more nuanced learning signals.

**Trade-offs:**
1. **Simplicity vs. Complexity:** GRPO removes the critic component, simplifying implementation and saving memory, but this may result in less robust performance compared to more complex methods.
2. **Performance vs. Readability:** The method can enhance emergent reasoning through pure-RL training but may sacrifice readability in reward structures.
3. **Generalization vs. Specificity:** Utilizing rule-based rewards (e.g., answer correctness and format) may ensure higher alignment with specific goals, but may not generalize well across different tasks.

## Feedback Recorded
- Error type: incomplete_coverage
- Score: 2/5
- Critique: "Missed process reward models — for sparse-reward tasks PRM is the central approach (see Lightman 2023, Uesato 2022). No discussion of reward hacking trade-off (Gao 2023). GRPO mentioned but not connected to variance reduction theory."

## Improved Answer (session: demo:reward_shaping_v2)

To design reward shaping for agentic RL tasks with sparse rewards, consider the following approaches:

1. **Process Reward Models (PRMs)**: These models supervise each reasoning step rather than just the final answer, which enhances credit assignment in sparse environments.
   - **Trade-off**: Effective for sparse rewards but requires careful design to ensure correct step supervision.

2. **Rule-based Rewards**: Implement rewards based on specific criteria like answer correctness and format without using a learned model, ensuring straightforward evaluation.
   - **Trade-off**: Simplifies reward assignment but may lack flexibility in complex tasks where learned behavior is beneficial.

3. **Proxy Rewards**: Use surrogate measures to simplify the reward landscape, which can mitigate the stinginess of sparse rewards.
   - **Trade-off**: This can lead to reward hacking, where the learned behavior diverges from the true objective as optimization hardens.

4. **Scaling Laws**: Refer to empirical findings that suggest the importance of balancing optimization intensity with reward model size to avoid divergence from objectives.
   - **Trade-off**: While deeper optimizations can yield better general solutions, they may complicate the reward landscape and potentially degrade agent performance.

Ultimately, you will need to monitor and evaluate the effects of these approaches, balancing between complexity and effectiveness for your specific RL task.
EOF
