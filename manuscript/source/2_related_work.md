# 2 Related work

## 2.1 Real-time frequency estimation

Several experiments follow a qubit frequency with estimation and feedback. @shulman2014 used a Bayesian method to estimate the splitting of a spin qubit faster than its surroundings changed, and lengthened its coherence time from tens of nanoseconds to more than 2 µs. Later work on spin qubits followed two fluctuating parameters at once [@berritta2024a], and added a physical model of the drift and measurement times that adapt to earlier outcomes [@berritta2024b]. In superconducting qubits, @vepsalainen2022 estimated the offset from repeated Ramsey measurements, while @berritta2025 chose each measurement so that it divides the likely frequencies in two, much like a binary search. For a qubit that jumps between two frequencies, a single measurement can be enough to correct it [@berritta2026b].

Most of these studies improve the estimator or the measurement sequence on a device. The pulse itself has been studied in simulation by @oren2026, who tracked a fluctuating frequency with single-shot Ramsey measurements and with a shaped pulse whose response is close to a step, and found a lower noise floor for the shaped pulse. Our Bayesian tracker, which serves as a model-based reference for the learned controller, uses a fixed probe and is therefore simpler than the estimators above.

## 2.2 Drift control and clock servos

Other work detects or corrects drift in the errors of gates and circuits. @proctor2020 detected drift from its spectrum in experiments on a trapped-ion qubit, and then reduced it. In a recent preprint, a variant of linear–quadratic–Gaussian control regulated the gates of a superconducting processor over a week [@marceaux2026]. Another preprint proposes two calibration protocols, one of which updates the settings after every shot, and tests them in numerical simulations [@magann2025].

Optical clocks solve a closely related problem, since a laser has to follow an atomic resonance. A common servo measures on both sides of the line and integrates the difference [@ludlow2015], and one strontium clock feeds this difference to a digital PID controller [@nicholson2015]. If the sides are always measured in the same order, correlated noise can lead to servo errors [@lindvall2023].

## 2.3 Learning in measurement and control

Machine learning is now used in many parts of quantum technology, from the analysis of measurements to feedback [@krenn2023]. In estimation, networks have been trained to choose the measurement settings while a Bayesian method processes the outcomes [@fiderer2021; @belliardo2024]. Our setting is the reverse, with a fixed measurement and a learned agent that chooses the correction. @borah2021 compared an agent with Bayesian feedback in simulation, although for a different task, the cooling of a system in a double-well potential. The closest example we found in form is an optical cavity, where an agent trained with Q-learning kept a laser locked for eight days on average despite slow drift [@fazzari2024].

## 2.4 Evaluation of learned controllers

Results of reinforcement learning vary between training runs. Changing only the random seed can give statistically different results [@henderson2018], and averages over a few runs can mislead when no uncertainty is given [@agarwal2021]. Simple methods can also be stronger than expected. On standard control tasks, a random search over linear policies matched the sample efficiency of the best methods of its time [@mania2018]. For these reasons we trained ten models for each probe and each set, report intervals over models, and compare PPO with classical controllers on the same test episodes.
