

def table_3(s):
    """Lock within ±1 kHz for every controller and probe, averaged over the three sets of tests."""
    rows = [["Controller", "Probe", "One-factor tests (34)", "Without nominal repeats (27)", "Joint grid (25)"]]
    for models in SEEDS:
        for probe, name in (("dither", "Dither"), ("rabi", "Centered Rabi")):
            rows.append([f"PPO, {models} models", name, *(iv(s.ppo(probe, t, models=models)) for t in SETS)])
    for key, label, name in ((("bayes", "dither"), "Nominal Bayesian tracker", "Dither"), (("bayes", "rabi"), "Nominal Bayesian tracker", "Centered Rabi"),
                             (("matched", "dither"), "Matched Bayesian tracker", "Dither"), (("matched", "rabi"), "Matched Bayesian tracker", "Centered Rabi"),
                             (("pid", "dither"), "Configured PID", "Dither"), (("oracle", "none"), "Oracle", "None"), (("none", "none"), "No control", "None")):
        rows.append([label, name, *(f"{s.mean(key, t):.1f}" for t in SETS)])
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    supplement = Supplement(Scores())
    folder = ROOT / "results/tables"
    folder.mkdir(parents=True, exist_ok=True)
    clean = lambda cell: re.sub(r"\^a\^|\*", "", cell).strip().rstrip("^")
    for name, rows in {"3": table_3(supplement.s), **supplement.rows}.items():
        with open(folder / f"Table_{name}.csv", "w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows([clean(cell) for cell in row] for row in rows)
    sys.exit(0 if supplement.compare() else 1)
