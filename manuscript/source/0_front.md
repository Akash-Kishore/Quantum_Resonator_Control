::: {custom-style="Paper Title"}
Separating probe and controller effects in simulated qubit frequency tracking with reinforcement learning and classical control
:::

::: {custom-style="Author Name"}
Akash Kishore
:::

::: {custom-style="Author Details"}
Dayananda Sagar College of Engineering, Bengaluru, India
:::

::: {custom-style="Author Details"}
Corresponding author: dsce.akashkishore@gmail.com
:::

::: {custom-style="Author Details"}
ORCID: 0009-0005-8128-5355
:::

::: {custom-style="Front Heading"}
Abstract
:::

The frequency of a qubit drifts, and feedback can keep the drive on resonance. Reinforcement learning is one way to design this feedback, but its success also depends on what is measured. To separate the influence of the measurement from that of the controller, we compare, in simulation, agents trained with proximal policy optimization (PPO), a Bayesian tracker and a proportional–integral–derivative (PID) controller, all under the same drift and with the same number of shots. The measurement is either a single Rabi probe at the drive frequency or a two-point dither, which measures on both sides of it. The main outcome is the share of time steps with an error within ±1 kHz. With ten newly trained models per probe, the dither raised this share for PPO by 24.5 percentage points (95% interval 22.5 to 26.5) in 34 tests that change one factor at a time, and by 20.2 points (17.7 to 22.7) on a grid of 25 combinations of drift and readout error. For a given probe, PPO and the classical controllers differed by 2.5 to 7.8 points. PPO was behind both of them with the dither, and with the single probe its order relative to the tracker depended on the tests. In three further settings, measuring on one fixed side served the Bayesian tracker about as well as the dither once the readout error was calibrated. The pulses were ideal, so these results do not predict the performance of a real device.

**Keywords** Qubit frequency drift · Feedback control · Reinforcement learning · Proximal policy optimization · Bayesian estimation · Quantum control
