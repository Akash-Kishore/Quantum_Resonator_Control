# 5 Discussion

## 5.1 The probe

In this benchmark, replacing the centered probe with a dither changed the average lock more than replacing PPO with a classical controller on the same probe. The physics behind this is well known. Because the response to a centered pulse is symmetric about the resonance (Eq. 5), a small shift changes the signal only in proportion to its square, and the sign of the shift is lost. On the side of the line, the signal changes in proportion to the shift and keeps its sign [@degen2017]. Dither takes half of its shots on each side, as optical clocks have long done [@nicholson2015; @ludlow2015]. Our comparison measures the size of this effect, and that of a change of controller, under the same simulated drift.

For a laboratory that wants to hold a drifting qubit on resonance, the results suggest checking whether the measurement shows the direction of a small error before replacing the controller. We have not tested this on a device.

The direction can also be obtained from one side of the line. In clocks this would be enough in principle, but probing both sides makes the lock insensitive to slow changes in the probe intensity, the line width and the detection efficiency [@ludlow2015]. Our follow-up showed a similar pattern for the readout. When the readout error was the 2% that the Bayesian tracker assumed, the flank and the dither were practically equal. When it was 20%, the lock fell to 26.5% with the flank but stayed at 91.8% with dither. @berritta2025 describe a related effect in simulations of a Bayesian frequency estimator: when errors of state preparation and measurement were left out of its model, some estimation errors became very large, and using the correct values made such cases rarer. A fixed flank with a calibrated readout may therefore be a workable alternative to dither, although we tested it only with the Bayesian tracker and in three settings.

## 5.2 The controllers

On average, PPO with dither did not reach the classical controllers. This does not show that reinforcement learning is unsuited to such tasks, because the benchmark leaves little to improve: the better classical controller came within 1.1 points of the oracle. The benchmark may also favor the tracker, which in the nominal condition assumes the same drift, line shape and readout error as the simulator.

The single tests fit this explanation only in part, and none was designed to test it. With dither, PPO was ahead of the tracker in the tests with an action delay, which the tracker does not model, and at a Rabi rate of 2.5 kHz, where the tracker assumes twice the true rate. At a Rabi rate of 10 kHz its assumption was also wrong, yet the tracker held 86.9% and PPO 32.4%. The PID makes no such assumptions and was still ahead of PPO on both sets of tests, so a matching model can be only part of the reason.

With a delay of one step, PPO held 60.6%, and the oracle, which also ignores the delay, held only 35.9%. PPO was therefore ahead of controllers that were not built for delays. We did not test a tracker or a PID designed for them.

With centered Rabi, even a simple hill-climbing rule came within 2.8 points of PPO on both sets of tests (Supplement, Section S7). Simple rules are a useful reference for learned controllers, as others have found for standard control tasks [@mania2018].

Studies of other tasks also report mixed results. In simulated cooling of a double-well system, an agent and a Bayesian feedback rule reached similar fidelities when both were given an ideal estimate of the state, but the agent did much better when both received the noisy measurement signal [@borah2021]. In an experiment on qubit initialization, a trained agent matched simple threshold rules that are close to optimal when the readout is strong, and agents with memory needed fewer measurement rounds than such rules when it is weak [@reuer2023]. In gate design on a superconducting processor, deep reinforcement learning did about as well as other black-box optimizers or slightly better [@baum2021], and in simulated frequency estimation with dephasing, neural networks that choose the measurement times outperformed established rules [@fiderer2021]. These tasks differ from ours, so the numbers cannot be compared.

## 5.3 Variation between trained models

Models trained with the same settings did not all perform alike. Of the 30 dither models, one reached only 45.8% in the one-factor tests, while the other 29 reached 72.0% to 81.6%. Such variation between random seeds is known in reinforcement learning [@henderson2018]. In our interim set, one weak model out of ten was enough to make two of the comparisons with dither uncertain. The validation step did not prevent this, because it chose among the versions of one run and never between runs. We suggest training several models and testing each one before use.

All PPO models in the main text were trained in the nominal condition only. In robotics, randomizing the simulator during training has helped networks trained on simulated images to work on real ones [@tobin2017]. Two variants of this kind scored lower than plain PPO in our first set of models. However, those models were trained on replayed episodes, and their training had further faults (Supplement, Section S1). We therefore cannot say whether such training helps when it is done correctly.

## 5.4 Limits

All results come from one simulated qubit with an analytic line shape, and the 100 µs pulse has no decoherence. In a recent study, two superconducting qubits had average relaxation times of about 0.17 ms [@berritta2026a], so relaxation during such a pulse would not be negligible for them. The drift settings were chosen for the benchmark without fitting them to a device. Measured changes can be larger: in one superconducting qubit they ranged from 5 to 140 kHz [@schlor2019], while our telegraph drift jumps by 3 kHz. For these reasons the lock values should not be read as predictions for hardware.

We matched the number of shots but not the measurement time, and the drift per step does not grow with the number of shots. Both sides of the dither also see the same frequency, although a real qubit could drift between them. In optical clocks that use Rabi pulses, always probing the two sides in the same order can bias the lock when the noise is correlated in time [@lindvall2023]. Our simulation cannot show such errors.

We used one learning algorithm and one network size. PPO was tuned with the dither probe only, which may favor dither when the probes are compared, and it was not trained with the fixed flank. The reward uses the true error, which a laboratory does not have. Reinforcement learning can also be trained on measurement outcomes [@sivak2022; @reuer2023], but we did not test this with PPO.

The three sets of models were scored on the same test episodes, and the averages give every test equal weight, however often such conditions occur in practice. This matters most for the comparison of PPO and the tracker with centered Rabi, whose direction changed between the two sets of tests.
