# D training lane scheduling addendum

The user authorized starting D training while C or B evaluations are active, in the sequence dither 101–110, Rabi 101–110, and Ramsey IQ 101–110. The previously sealed research design and all deadlines remain in force. D evaluation retains its scheduled position after the priority evaluation work.

Use the measured launch gate from `logs/B_measured_admission.json`, including its reserve, and the existing CPU, disk, VRAM, and RAM reserves. D requires GPU temperature below 83 °C. Keep one training job and one evaluation job at most. For resource pressure, suspend D first. C and B evaluations retain their priority and are exempt from pressure suspensions under this addendum. D also yields when launching the next priority evaluation would lack headroom. The unchanged terminal deadline still applies.

The three frozen D configurations use eight SB3 subprocess environments. In the advancing D production route, the same pinned SB3 worker pipe loop can omit unused child algorithm imports after the original and lean paths produce bit-identical results with the same seed and actions for 2,000 steps in each probe and reset mode. Before-and-after worker memory and the parity result are saved by the bounded preflight. The original PPO settings, worker count, checkpoint selection, validation cadence, seeds, observation, reward, and normalization remain unchanged.

Measure the first D model's process-tree RAM and training throughput. Record the live samples and the completed run's figures in the decision record.
