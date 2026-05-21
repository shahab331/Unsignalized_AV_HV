# Chapter 5 — Game-Theoretic MARL Framework with Offline Pre-training

## 5.1 Stackelberg-Markov Game formulation

A standard Markov Game (Littman, 1994) is the tuple
$\mathcal{G} = (N, \mathcal{S}, \{\mathcal{A}_i\}_{i\in N}, P, \{R_i\}_{i\in N}, \gamma)$.
At unsignalized intersections, however, agents do *not* act simultaneously in equal capacity — empirical evidence (Markkula et al., 2020) shows that one agent commits first (the *leader*) and the others best-respond (the *followers*). The thesis therefore adopts a **Stackelberg-Markov Game** (Fisac et al., 2019; Liu et al., 2021):

$$
\mathcal{G}_S = (N, \mathcal{S}, \{\mathcal{A}_i\}, P, \{R_i\}, \gamma, \mathcal{L}, \pi_L^{\text{Stackelberg}}, \pi_F^{\text{Stackelberg}})
$$

where $\mathcal{L} : \mathcal{S} \to 2^N$ assigns the leader role at each state, and

$$
\pi_L^{*} = \arg\max_{\pi_L}\; \mathbb{E}\big[R_L \mid \pi_L, \pi_F^{*}(\pi_L)\big], \qquad
\pi_F^{*}(\pi_L) = \arg\max_{\pi_F}\; \mathbb{E}\big[R_F \mid \pi_F, \pi_L\big].
$$

**Role assignment.** The SEE conflict records contain the empirical first-time-at-conflict-point ordering — the agent arriving earlier is the empirical leader. At run-time the role is assigned by a learned classifier consuming (relative pose, relative velocity, lane priority, traffic-control attributes); trained on the SEE labels.

## 5.2 Observation, action, and reward spaces

**Observation.** Each agent $i$ observes
$$
o_i = \big(\text{ego state}, \{\text{neighbours within 50 m}\}, \text{lane graph}, \text{traffic-control flags}, \text{role indicator}\big)
$$
serialised through a Graph-Attention encoder (Veličković et al., 2018) over the local lane graph followed by a Transformer aggregator over neighbour features, into a 128-d embedding.

**Action.** Continuous longitudinal acceleration $a\in[-4,3]$ m/s² and lateral lane-offset $\Delta y\in[-1,1]$ m, executed by a low-level kinematic controller.

**Reward.** A multi-objective composition
$$
R_i = w_{\text{prog}}R_{\text{prog}} + w_{\text{safe}}R_{\text{safe}} + w_{\text{comf}}R_{\text{comf}} + w_{\text{rule}}R_{\text{rule}} + w_{\text{vru}}R_{\text{vru}}
$$
where $R_{\text{prog}}$ rewards goal-progress, $R_{\text{safe}}$ penalises TTC < 2 s and PET < 1.5 s, $R_{\text{comf}}$ penalises jerk and RMS acceleration, $R_{\text{rule}}$ penalises lane and stop/yield violations, and $R_{\text{vru}}$ penalises any decrease in margin to a VRU below 2 m.

## 5.3 Offline pre-training: Conservative Q-Learning

The pre-training stage fits a Q-function to the SEE corpus with CQL (Kumar et al., 2020):

$$
\mathcal{L}_{\text{CQL}}(\theta) = \alpha\, \mathbb{E}_{s\sim\mathcal{D}}\Big[\log\sum_a \exp Q_\theta(s,a) - \mathbb{E}_{a\sim\pi_b}Q_\theta(s,a)\Big] + \mathcal{L}_{\text{TD}}(\theta).
$$

The behaviour policy $\pi_b$ is the empirical action distribution recovered from SEE trajectories by inverse kinematics. CQL is applied separately to the leader Q-function $Q_L$ and the follower Q-function $Q_F$.

## 5.4 Online fine-tuning: Stackelberg-MAPPO

After offline pre-training, the policy is fine-tuned in the CARLA-SUMO co-simulation with MAPPO (Yu et al., 2022), modified by a Stackelberg solver:

```
Algorithm 2.  Stackelberg-MAPPO (online fine-tuning)
─────────────────────────────────────────────────────
Initialise π_L, π_F from CQL pre-training
Initialise centralised critics V_L, V_F
for iteration k = 1..K do
    collect rollouts in CARLA-SUMO with role-assigned policies
    for each interaction (s, a_L, a_F, r_L, r_F, s'):
        a_F* = π_F(s, a_L)               # follower best-responds (one-step look-ahead)
        â_L = arg max_{a_L} E[r_L | a_L, a_F*]
        store (s, â_L, a_F*, r_L, r_F, s')
    update π_L using PPO clip on leader trajectories
    update π_F using PPO clip on follower trajectories
    KL-regularise against the CQL prior π_offline to prevent forgetting
end for
```

Two design choices stabilise training:

1. **Opponent-modelling.** Each role policy is augmented with a learned model of the other role's policy parameters conditioned on observed history, making the Stackelberg "first-mover-anticipates-follower" reasoning explicit (Foerster et al., 2018; He et al., 2016).
2. **KL anchor to the offline prior.** A $\beta\,\mathrm{KL}\!\big[\pi_\theta\,\|\,\pi_{\text{offline}}\big]$ term prevents online updates from drifting too far from real-data behaviour.

## 5.5 Mixed-traffic generalisation: population play

To prevent over-fitting to a single HV/VRU style, the SEE behavioural labels are used to construct a population of opponents — HV-aggressive, HV-normal, HV-cautious, Ped-cautious, Ped-rushed, Cyclist-with-flow, Cyclist-against-flow. Each rollout samples a profile; the AV policy is trained against a progressively harder curriculum (Vinyals et al., 2019).

## 5.6 VRU-specific design

- The safety reward $R_{\text{safe}}$ is *non-symmetric* — the AV is penalised more heavily for VRU proximity violations than for vehicle ones.
- VRU policies during training are SFM-driven (Chapter 4), not learning agents, because VRU behaviour is poorly captured by reward maximisation; instead the AV is forced to be robust to the *empirical* distribution of VRU behaviours.
- A "yield-to-VRU-in-crosswalk" hard safety filter (Mirchevska et al., 2018) replaces the policy's chosen action with maximum-comfortable deceleration whenever a VRU is within 1.5 s of the planned path inside or near a crosswalk.

## 5.7 Implementation

PyTorch 2.x with Ray RLlib for distributed rollouts. Pre-training: 4× NVIDIA A100 for ~36 h. Fine-tuning: 8× A100 for ~72 h. Hyperparameters are grid-searched over learning rate, KL coefficient, and CQL pessimism on a 10% validation split.
