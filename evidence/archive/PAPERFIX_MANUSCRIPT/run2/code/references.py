
"""Transcription of publisher, proceedings, and preprint records checked online."""
from analysis import TABLES, provenance, tab
from run_all import ROOT, commit, replace

RECORDS = [
    ("Fiderer", "VERIFIED", "Lukas J. Fiderer, Jonas Schuff, Daniel Braun", "Neural-Network Heuristics for Adaptive Bayesian Quantum Estimation",
     "PRX Quantum", 2021, "2, 020303", "10.1103/PRXQuantum.2.020303",
     "Develops learned experiment-design heuristics for adaptive Bayesian estimation; supplies no result for the present fixed tracker and stress grid.",
     "https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.2.020303"),
    ("Berritta", "VERIFIED", "Fabrizio Berritta, Jacob Benestad, Lukas Pahl, Melvin Mathews, Jan A. Krzywda et al.",
     "Efficient Qubit Calibration by Binary-Search Hamiltonian Tracking", "PRX Quantum", 2025, "6, 030335", "10.1103/77qg-p68k",
     "Demonstrates adaptive real-time frequency calibration of a resonantly driven qubit; supplies no PPO comparison.",
     "https://journals.aps.org/prxquantum/abstract/10.1103/77qg-p68k"),
    ("Vepsäläinen", "VERIFIED", "Antti Vepsäläinen, Roni Winik, Amir H. Karamlou et al.",
     "Improving qubit coherence using closed-loop feedback", "Nature Communications", 2022, "13, 1932", "10.1038/s41467-022-29287-4",
     "Uses experimental closed-loop feedback to stabilize transmon frequency and improve coherence; supplies no learned-controller ranking.",
     "https://www.nature.com/articles/s41467-022-29287-4"),
    ("Reuer", "VERIFIED", "Kevin Reuer, Jonas Landgraf, Thomas Fösel, James O’Sullivan, Liberto Beltrán et al.",
     "Realizing a deep reinforcement learning agent for real-time quantum feedback", "Nature Communications", 2023, "14, 7138", "10.1038/s41467-023-42901-3",
     "Demonstrates deep-RL quantum feedback for qubit initialization; supplies no frequency-drift tracking result.",
     "https://pubmed.ncbi.nlm.nih.gov/37932251/"),
    ("Google Quantum AI", "VERIFIED", "Volodymyr Sivak, Alexis Morvan, Michael Broughton, Rodrigo G. Cortiñas, Johannes Bausch et al.",
     "Reinforcement learning control of quantum error correction", "Nature", 2026, "655, 879–884", "10.1038/s41586-026-10759-2",
     "Uses quantum-error-correction detections to steer control parameters during operation and reports up to 3.5-fold improvement in logical error-rate stability under injected drift; supplies no per-qubit lock metric for this manuscript.",
     "https://doi.org/10.1038/s41586-026-10759-2"),
    ("Nicholson", "VERIFIED", "T. L. Nicholson, S. L. Campbell, R. B. Hutson, G. E. Marti et al.",
     "Systematic evaluation of an atomic clock at 2 × 10⁻¹⁸ total uncertainty", "Nature Communications", 2015, "6, 6896", "10.1038/ncomms7896",
     "Uses two-sided Rabi interrogation and a digital PID servo to steer an optical clock laser; supplies no transmon or nominal Bayesian tracker comparison.",
     "https://pmc.ncbi.nlm.nih.gov/articles/PMC4411304/"),
    ("Lindvall", "VERIFIED", "T. Lindvall, A. E. Wallin, K. J. Hanhijärvi, T. Fordell",
     "Noise-induced servo errors in optical clocks utilizing Rabi interrogation", "Metrologia", 2023, "60, 045008", "10.1088/1681-7575/acdfd4",
     "Analyses flicker-noise servo bias and the order of opposite side interrogations; supplies no acquisition-time estimate for these simulations.",
     "https://cris.vtt.fi/en/publications/noise-induced-servo-errors-in-optical-clocks-utilizing-rabi-inter/"),
    ("Pack", "VERIFIED", "Kevin Pack, Shai Machnes, Frank K. Wilhelm",
     "Benchmarking Optimization Algorithms for Automated Calibration of Quantum Devices", "arXiv preprint", 2025, "v4 revised 2026", "arXiv:2509.08555",
     "Benchmarks optimization strategies for automated calibration; supplies no evidence about the paired flank versus dither result.",
     "https://arxiv.org/abs/2509.08555"),
    ("Oren", "VERIFIED", "Itamar Oren, Luke I. Dyer, Calum Holker, Gerardo A. Paz-Silva, Chih Hwan Yang",
     "Approaching the Fundamental Limit of Single-Shot Qubit Frequency Tracking with an Adiabatic Tangentially-Modulated Pulse",
     "arXiv preprint", 2026, "v2", "arXiv:2608.06636",
     "Studies single-shot frequency tracking with a shaped pulse; supplies no drift-limited lock ceiling or comparison of the present probes.",
     "https://arxiv.org/abs/2608.06636"),
    ("Agarwal", "VERIFIED", "Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, Marc G. Bellemare",
     "Deep Reinforcement Learning at the Edge of the Statistical Precipice", "Advances in Neural Information Processing Systems",
     2021, "34, 29304–29320", "arXiv:2108.13264",
     "Studies uncertainty and robust aggregate comparisons in deep RL benchmarks; supplies no empirical quantum-control result.",
     "https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html"),
    ("Baum", "VERIFIED", "Yuval Baum, Mirko Amico, Sean Howell, Michael Hush, Maggie Liuzzi, Pranav Mundada et al.",
     "Experimental Deep Reinforcement Learning for Error-Robust Gate-Set Design on a Superconducting Quantum Computer",
     "PRX Quantum", 2021, "2, 040324", "10.1103/PRXQuantum.2.040324",
     "Demonstrates learned, robust gate-pulse design on superconducting hardware; supplies no ongoing drift tracker comparison.",
     "https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.2.040324"),
    ("Ludlow", "VERIFIED", "Andrew D. Ludlow, Martin M. Boyd, Jun Ye, E. Peik, P. O. Schmidt",
     "Optical atomic clocks", "Reviews of Modern Physics", 2015, "87, 637–701", "10.1103/RevModPhys.87.637",
     "Reviews optical clock interrogation, stabilization, and error budgets; supplies no comparison of the manuscript's simulated controllers.",
     "https://link.aps.org/accepted/10.1103/RevModPhys.87.637"),
]


def run(driver):
    commit("Record independently checked related-work metadata", ["references.py"])
    labels = ("reference", "status", "authors", "title", "venue", "year", "volume_article_pages",
              "doi_or_arxiv", "scope_and_limit", "source_url")
    table = tab(TABLES / "references_check.csv", [dict(zip(labels, record)) for record in RECORDS])
    note = ROOT / "docs/RELATED_WORK_CHECK.md"
    replace(note, """# Related-work claim check

- Cite Vepsäläinen et al. for experimental closed-loop stabilization of transmon frequency. Cite Reuer et al. for real-time deep-RL qubit initialization. Attribution of a drift-tracking benchmark or logical-stability improvement to Reuer et al. is unsupported.
- Attribute the logical error-rate stability improvement under injected drift to Sivak et al. The metric is distinct from a fraction of simulated steps within a detuning tolerance.
- Cite Nicholson et al. for two-sided Rabi interrogation with a digital PID servo in an optical clock. Cite Lindvall et al. for the sensitivity of servo bias to interrogation order. Neither establishes the timing or controller ordering of the present simulations.
- Cite Oren et al. as a preprint about shaped-pulse single-shot tracking. A controller lock ceiling in the current experiment is unsupported.
- Use Fiderer, Berritta, Pack, Agarwal, Baum, and Ludlow for their respective estimation, calibration, uncertainty, control, or metrology contexts. General superiority of PPO, a PPO mechanism, or quantum advantage in this work is unsupported by these sources.
""")
    return provenance(table, "references.py:run", [ROOT / "code/references.py"]) + [note]

