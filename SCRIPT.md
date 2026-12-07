# Narration script (13–15 min)
The same text is in each slide's speaker notes. Times in brackets are cumulative targets; at about 135 words a minute the script runs ~12.5 min, plus ~1 min of demo video and pauses.

## Slide 1: Value-Based vs. Policy-Gradient Agents for Lunar Landing

[0:00–0:25] Hi, I'm Aastha Chaudhary. This is Part 2 of my reinforcement learning project: a head-to-head comparison of a value-based agent, Double DQN, and a policy-gradient agent, PPO, on a lunar landing task. I'll cover what I built, how it performed, what changed from my Part 1 plan, and end with a demo.

## Slide 2: Can an agent learn to land, from reward alone?

[0:25–1:15] The task is Gymnasium's LunarLander. The lander starts high above the pad with a random push. At every step the agent picks one of four actions: do nothing, or fire the left, main or right engine. It has to come to rest between the flags without crashing, and it learns only from reward.

My research question from Part 1: how do Double DQN and PPO compare on final performance, sample efficiency, stability, training time and robustness? It matters because this toy problem has the structure of real control tasks like drone landing. And deep RL results swing with random seeds, so a careful multi-seed comparison is a contribution in its own right.

## Slide 3: Two families of RL, and how to compare them fairly

[1:15–2:05] Some background from my literature review. Value-based methods learn Q of s and a, the expected return of each action, and act greedily. DQN made this work with a replay buffer and a target network. Double DQN reduces overestimation by letting one network choose the action and the other evaluate it.

Policy-gradient methods adjust the policy directly. PPO's clipped objective keeps every update small, and GAE controls noise in the advantages.

On the right is the work behind my evaluation. A few seeds can mislead, implementation details matter, so I report the interquartile mean with bootstrap confidence intervals, following Agarwal et al.

## Slide 4: The task as an episodic MDP

[2:05–2:50] The MDP is the same as in Part 1. The state is eight raw numbers: position, velocity, angle, angular velocity, and two leg-contact flags. There are four discrete actions, so both agents compete on identical terms.

The reward is the built-in one. There are small shaping rewards for approaching the pad and staying level, +10 per leg touching down, a fuel cost for each engine, −100 for a crash and +100 for coming to rest. The shaping is potential-based, so it speeds up learning without changing the optimal policy. An average of 200 counts as solved.

## Slide 5: Two agents, same data budget

[2:50–3:40] Double DQN uses two hidden layers of 256 units to estimate action values. It trains on batches of 128 drawn from a 50,000-step replay buffer. The equation is the Double DQN target: the online network picks the next action, and the target network scores it. Exploration is epsilon-greedy, decaying over the first 12% of training.

PPO uses separate 64-by-64 actor and critic networks, collects data from 16 parallel environments, and updates with the clipped objective, clipping the policy ratio at 1 plus or minus 0.2.

The hyperparameters are the published defaults from my Part 1 table, and both agents get exactly the same number of environment steps.

## Slide 6: Experimental protocol: built to be reproducible

[3:40–4:25] For the protocol, each method trains on five seeds, kept separate from seed 0, which I used only for validation. Every run gets 500,000 steps.

Every 10,000 steps, the policy plays 10 deterministic episodes, and those scores make the learning curves. At the end, each policy plays 100 test episodes on unseen seeds. A success means coming to rest between the flags without crashing. Robustness tests rerun the trained policies under wind, turbulence and changed gravity, with no retraining. For statistics I use the IQM, bootstrap confidence intervals, and the probability of improvement.

## Slide 7: Both agents written from scratch in PyTorch

[4:25–5:10] Both agents are written from scratch in PyTorch. Stable-Baselines3 is only a reference check. There's one module per algorithm, a shared module for seeding and evaluation, a training script that produces a complete run, and scripts for robustness and analysis.

One decision mattered a lot: hitting the 1,000-step time limit is not a crash, so neither agent treats it as a terminal state. PPO, for example, adds the value of the final state. A hovering agent hits that limit constantly, so getting this wrong would quietly distort training. Every run also saves its config and seed, so one script reproduces everything.

## Slide 8: What changed from the Part 1 plan, and why

[5:10–6:10] Several things changed from Part 1. The biggest is the budget. I trained on a two-core CPU, where one million steps of DQN takes 15 minutes. The full 90-run plan would have taken over four hours, so the main comparison uses 500,000 steps and five seeds. I kept two full one-million-step validation runs, which turn out to matter.

The ablations and sparse-reward experiment didn't fit the budget. The code supports both, so they're future work.

The most useful lesson was a metric bug. I originally required both leg-contact flags to count a landing, but Box2D turns those flags off once the lander is at rest. I caught it by inspecting individual episodes and re-scored every run. The returns were unchanged.

## Slide 9: DQN solves the task; PPO is still hovering at 500k

[6:10–6:55] Here are the learning curves. The line is the IQM across five seeds, and the band is a 95% confidence interval.

Double DQN, in blue, stops crashing by about 100,000 steps and passes 200 at around 200,000. PPO, in orange, quickly learns to avoid crashing, then sits on a long plateau around −170 and is still climbing slowly when the budget runs out.

This is the staged learning I predicted in Part 1: avoid the crash, hover, then learn to land. PPO hasn't reached the last stage yet.

## Slide 10: Final test: 100 held-out episodes per seed

[6:55–7:40] On the final test, each dot is one seed over 100 unseen episodes. Double DQN reaches an IQM return of 229, with a confidence interval from 198 to 265. Four of five seeds are above 200, and 80% of episodes end in a clean landing. PPO scores −62 and never lands. It hovers until the clock runs out.

Every DQN run beats every PPO run, so the probability of improvement is 1 and the intervals don't overlap. By my Part 1 criterion, that's a meaningful difference. Note that landing rates vary widely across DQN seeds, from 61% to 99%.

## Slide 11: Samples vs. seconds: each method wins one

[7:40–8:20] Efficiency has two sides, and each method wins one. On samples, DQN wins: all five seeds reached 200, with a median of 130,000 steps, while no PPO seed got there. That's the replay buffer reusing data, while PPO discards its data after each update.

On wall-clock time, PPO wins. It needed 1.6 minutes for 500,000 steps against 7.2 for DQN, so it's 4.6 times faster. Which one is more efficient depends on whether your bottleneck is collecting data or computing.

## Slide 12: Given 1M steps, PPO solves it too

[8:20–9:05] So is PPO just worse? The one-million-step validation runs say no. PPO leaves its plateau around 450,000 steps and reaches 200 at 860,000. DQN got there at 190,000.

In wall-clock terms, both reach 200 in about three minutes. And PPO's final policy lands more often, 92% against 84%, even though DQN's return is higher. This is one run per method, so it's a sanity check, not a statistical result. But it shows the 500k result reflects the budget, not a broken PPO. Stable-Baselines3 agrees: its PPO also failed to land at 500k, and its DQN scored 229, matching mine.

## Slide 13: Robustness: wind, turbulence and gravity never seen in training

[9:05–9:55] For robustness, I tested every policy, without retraining, under wind, turbulence and changed gravity.

Double DQN degrades sharply. It lands 79% of the time normally, but only 48% at the strongest wind, 48% under turbulence and 46% under heavier gravity. Lighter gravity actually helps. The one-million-step DQN, in light blue, is no better, so more training didn't buy robustness.

The one-million-step PPO holds up much better, landing 90% of the time under turbulence and 100% under heavy gravity, though strong wind still drops it to 54%. One possible reason is that PPO's stochastic training visits more varied states. But that's a single PPO seed, so I'd want more runs before claiming it.

## Slide 14: Part 1 hypotheses, scored against the evidence

[9:55–10:40] Scoring my hypotheses: H1, that DQN is more sample-efficient, is supported at both budgets. H3, that PPO is faster in wall-clock time, is supported per step, though time to solve is about even. H2, that PPO is more stable, is inconclusive. PPO has fewer sudden drops, but a wider spread across seeds, and it hadn't converged. H6, robustness, is partly supported: performance dropped, but turbulence and heavy gravity hurt as much as strong wind. H4 and H5 weren't tested.

The main challenges were the hovering plateau, the metric bug, and the DQN compute cost.

## Slide 15: What the agents actually learned

[10:40–12:05] Here's the demo. Every clip starts from the same initial condition.

[Play.] DQN after 50,000 steps doesn't crash, but it hovers and burns fuel. At 200,000 steps it reaches the pad but keeps firing, so it never comes to rest. Cutting the engine is the last thing it learns. At 500,000 steps it lands cleanly and scores 250.

Now PPO at 500,000 steps: the plateau from the curves, a steady hover until the time limit. And PPO at one million steps, descending and landing.

Finally, DQN under strong wind and heavy gravity, conditions it never saw. In these episodes it still lands, but across 50 episodes these conditions cut its success to about half.

## Slide 16: A simulator score is not a safety case

[12:05–12:50] A few ethical and practical points. First, safety: 80% success means one landing in five fails, and most failures here are crashes. A real system would need far higher reliability and a safe fallback.

Second, distribution shift. Success roughly halved under conditions the agent never saw, which is what happens when a policy trained in simulation meets the real world.

Third, reward isn't the goal. At one million steps DQN had the higher return, but PPO landed more often.

And finally, honest reporting. My conclusions changed with the budget and with a metric bug, so seeds, confidence intervals, disclosed changes and released code all matter.

## Slide 17: The better algorithm depends on what you are short of

[12:50–13:45] To conclude, the better algorithm depends on what you're short of. If samples are expensive, Double DQN reached 200 about four and a half times sooner. If compute is the limit, PPO is far cheaper per step, and time to solve is about even. If you need reliable landings, the one-million-step PPO landed more often and was more robust, though that's one seed.

My biggest lesson is that the budget decided the headline: at 500,000 steps, "DQN wins" is true but incomplete. The second is to check your metric by watching episodes.

Next, I'd run the full Part 1 plan with ablations, train with randomized wind and gravity, and try Rainbow-style improvements. Thank you.

## Slide 18: references

Reference slide; not narrated. Leave it on screen for a moment at the end of the recording.
