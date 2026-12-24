"""Check the settings stated in the Methods against the code and configuration files that produced the scores (read only).

Run:  python -B check_methods.py
"""
import ast
import json
import re
import sys

from check_text import number_tokens
from results_reference import HERE, NOMINAL, ONE, ROOT, SEEDS

QSTUDY = ROOT / "MiniProject_Sem4/qstudy"
read = lambda name: (QSTUDY / name).read_text(encoding="utf-8")


def defaults(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}


env, physics, controllers, train = read("envs.py"), read("qphysics.py"), read("controllers.py"), read("train_ppo.py")
c = defaults(env, "DEFAULT_CFG")
ppo = json.loads(read("configs/rl__dither__plain.json"))
assert ppo["ppo"] == json.loads(read("configs/rl__rabi__plain.json"))["ppo"]
gains = json.loads(read("configs/pid_gains.json"))["dither"]
p = ppo["ppo"]
kilo = lambda hz: f"{hz / 1000:g} kHz"
clip = float(re.search(r"(?m)^CLIP\s*=\s*([\d.e]+)", physics)[1])
text = (HERE / "3_methods.md").read_text(encoding="utf-8")
grid = {k: ast.literal_eval(re.search(rf"(?m)^{k}\s*=\s*([\[(].*?[\])])", read("tune_pid.py"))[1]) for k in ("KP", "KI", "KD")}
tuned = {line.split("|")[1].split(" ")[1] for line in read("docs/freeze_review_pack_v2.md").splitlines() if line.startswith("| tune__") and "seed 100)" in line and "| 1000000 |" in line}
minutes = [json.loads(f.read_text(encoding="utf-8"))["wall_seconds"] / 60 for f in (ROOT / "PAPERFIX_SEEDS/runs").rglob("train_summary.json")]
assert len(minutes) == 20 and len(tuned) == 8, (len(minutes), len(tuned))
record = (ROOT / "PAPERFIX/docs/ENVIRONMENT_RECORD.md").read_text(encoding="utf-8")
sharing = len({s + w for s in SEEDS["original"] for w in range(p["n_envs"])})

facts = [
    f"$\\Delta_{{\\max}} = 3$ kHz" if c["action_scale"] == 3000 else "?", f"resolution of a {c['dac_bits']}-bit control over ±{clip / 1000:g} kHz, which is {2 * clip / 2 ** c['dac_bits']:.1f} Hz",
    f"a step size $\\sigma$ of {c['drift_sigma']:g} Hz, also limited to ±{clip / 1000:g} kHz", f"An episode has {c['horizon']} steps", f"random offset within ±{kilo(c['init_offset'])}", f"The first {c['burn_in']} steps are left out",
    f"remaining {c['horizon'] - c['burn_in']} steps", f"Both are {100 * c['e01']:g}% in the nominal condition", f"Centered Rabi takes all {c['shots']:,} shots at the drive frequency",
    f"takes {c['shots'] // 2} shots with the drive shifted by $+\\delta$ and {c['shots'] // 2} with it shifted by $-\\delta$, where $\\delta = {c['dither_delta'] / 1000:g}$ kHz",
    f"nominal Rabi rate of {kilo(c['omega'])} it lasts {1e6 / (2 * c['omega']):g} µs", f"take {c['shots'] / (2 * c['omega']):.1f} s per step at {c['shots']:,} shots",
    f"\\frac{{\\left| e_t \\right|}}{{{c['reward_width'] / 1000:g}\\ \\mathrm{{kHz}}}} \\right) - {c['action_penalty']} \\left| a_t \\right|",
    f"each update uses {p['n_steps']} steps from each of them, ten passes over the data and minibatches of {p['batch_size']}" if p["n_epochs"] == 10 and p["n_envs"] == 8 else "?",
    f"The learning rate is 3 × 10^−4^, the discount factor {p['gamma']}, the advantage parameter {p['gae_lambda']}, the clipping range {p['clip_range']}, the entropy coefficient {p['ent_coef']:g}, the value coefficient {p['vf_coef']} and the gradient norm limit {p['max_grad_norm']}" if p["learning_rate"] == 3e-4 else "?",
    f"trained for just over {ppo['total_steps']:,} steps", f"After every {ppo['val_every']:,} steps", f"the best of these {ppo['total_steps'] // ppo['val_every']} versions",
    f"Gains {gains['gaussian']['kp']}, {gains['gaussian']['ki']} and {gains['gaussian']['kd']:g} from a grid search", f"Under Ornstein–Uhlenbeck drift they were {gains['ou']['kp']}, {gains['ou']['ki']:g} and {gains['ou']['kd']:g}",
    f"gives {len(ONE)} tests of 300 episodes each", f"{len(ONE) - len(NOMINAL)}.", f"used {sharing} different episodes where {len(SEEDS['original']) * p['n_envs']} were intended",
    f"Training one new model took {min(minutes):.0f} to {max(minutes):.0f} minutes", f"chosen from {len(grid['KP']) * len(grid['KI']) * len(grid['KD'])} combinations by their lock on 200 separate tuning episodes",
    "chosen from eight combinations, each trained once with the dither probe for 1,000,000 steps", "100 for each of four conditions", "Python " + re.search(r"\| python \| ([\d.]+)", record)[1],
    "two hidden layers of 128 tanh units", "Pulled back toward zero by 5% of the offset per step", "rates from 0.005 to 0.5 per step", "two levels 3 kHz apart with a probability of 2% per step", "Amplitude 3 kHz and a period of 60 to 120 steps",
    "NumPy 1.26.4", "PyTorch 2.1.2", "Stable-Baselines3 2.2.1", "Gymnasium 0.29.1"]
code = {"theta 5%": "theta=0.05, amp=3000.0" in physics, "1/f rates": "[0.5, 0.2, 0.08, 0.03, 0.012, 0.005]" in physics, "telegraph 2%, half amplitude": "r.random() < 0.02" in physics and "self.amp * self.state * 0.5" in physics,
        "sinusoid period": "r.uniform(60, 120)" in physics, "network": re.search(r"net_arch=dict\(pi=\[128, 128\], vf=\[128, 128\]\)|\[128, 128\]", train) is not None, "tanh": "Tanh" in train or "activation_fn" not in train,
        "tracker grid": "601" in controllers, "tracker window 5 kHz": "5000" in controllers,
        "200 tuning episodes": "200 episodes" in read("tune_pid.py"), "validation 4 x 100": "4 cells x 100 episodes" in train}
missing = [f for f in facts if f not in text]
bad = [k for k, v in code.items() if not v]
print(f"Methods: {len(facts) - len(missing)} of {len(facts)} statements match the settings in the code; {len(code) - len(bad)} of {len(code)} code checks hold")
for f in missing:
    print("  NOT IN TEXT:", f)
for b in bad:
    print("  CODE DIFFERS:", b)
print("  versions in the record:", re.findall(r"\| (numpy|torch|stable[-_]baselines3|gymnasium|scipy) \| ([\d.]+)", record))
if __name__ == "__main__":
    sys.exit(1 if missing or bad else 0)
