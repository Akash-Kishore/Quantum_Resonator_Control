# 6 Conclusion

We compared probes and controllers for keeping a simulated qubit on resonance while its frequency drifts. Changing from a centered Rabi probe to a two-point dither raised the average lock of PPO within ±1 kHz by 24.5 points in the one-factor tests and by 20.2 points on the joint grid. With dither, PPO remained behind a nominal Bayesian tracker and a configured PID, by 2.5 to 7.8 points. With centered Rabi, the order of PPO and the tracker differed between the two sets of tests. The values come from ten newly trained models per probe that share no training data, and they agree in direction with those of the original models. For the tracker, a fixed flank matched the dither as long as the readout error was known.

These results hold for simulation only. The next step is to repeat the comparison on a device with equal measurement time. In simulation, PPO could also be trained with the fixed flank, and with a reward taken from the measurements instead of the true error.
