"""Small CPU categorical actor/critic for a variable number of legal ECBL moves."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .environment import MOVE_FEATURES, STATE_FEATURES


@dataclass
class Transition:
    state: np.ndarray
    moves: np.ndarray
    action: int
    logp: float
    value: float
    reward: float


class Policy:
    format = "ecbl_ppo/v1"

    def __init__(self, seed=0, hidden=24):
        rng = np.random.default_rng(seed)
        self.parameters = {}
        for name, inputs in (("actor", len(MOVE_FEATURES)), ("critic", len(STATE_FEATURES))):
            self.parameters[name+"_w"] = rng.normal(0, 1/np.sqrt(inputs), (inputs, hidden))
            self.parameters[name+"_b"] = np.zeros(hidden)
            self.parameters[name+"_out"] = rng.normal(0, .1/np.sqrt(hidden), hidden)
        self.parameters["critic_offset"] = np.zeros(1)
        self.metadata = {}

    def _network(self, name, x):
        p = self.parameters
        hidden = np.tanh(x @ p[name+"_w"] + p[name+"_b"])
        return hidden, hidden @ p[name+"_out"]

    def distribution(self, moves):
        hidden, scores = self._network("actor", moves)
        scores = scores - scores.max()
        logp = scores - np.log(np.exp(scores).sum())
        return hidden, logp, np.exp(logp)

    def value(self, state):
        return float(self._network("critic", state)[1] + self.parameters["critic_offset"][0])

    def choose(self, state, moves, rng):
        _, logp, prob = self.distribution(moves)
        index = int(rng.choice(len(prob), p=prob))
        return index, float(logp[index]), self.value(state)

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = dict(format=self.format, state_features=STATE_FEATURES, move_features=MOVE_FEATURES,
                    metadata=self.metadata if metadata is None else metadata)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, info=json.dumps(info, allow_nan=False), **self.parameters)
            os.link(tmp, path)  # publish only a complete checkpoint, never replace an existing run
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(archive["info"].item())
            if (info["format"] != cls.format or tuple(info["state_features"]) != STATE_FEATURES
                    or tuple(info["move_features"]) != MOVE_FEATURES):
                raise ValueError("checkpoint has incompatible observation or policy schema")
            hidden = len(archive["actor_b"])
            if not hidden:
                raise ValueError("empty policy")
            model = cls(hidden=hidden)
            for name, target in model.parameters.items():
                value = archive[name]
                if value.shape != target.shape or not np.isfinite(value).all():
                    raise ValueError(f"invalid checkpoint parameter {name}")
                target[:] = value
        model.metadata = info["metadata"]
        return model


def advantages(path, bootstrap, gamma=1., gae_lambda=.95):
    """One continuous trajectory, including all its round boundaries."""
    result = np.empty(len(path))
    following, carry = bootstrap, 0.
    for i in reversed(range(len(path))):
        t = path[i]
        delta = t.reward + gamma * following - t.value
        carry = delta + gamma * gae_lambda * carry
        result[i], following = carry, t.value
    return result


class PPOTrainer:
    def __init__(self, policy, seed=0, rate=.003, clip=.2, entropy=.01):
        self.policy, self.rate, self.clip, self.entropy = policy, rate, clip, entropy
        self.rng = np.random.default_rng(seed)
        self.m = {k: np.zeros_like(v) for k, v in policy.parameters.items()}
        self.v = {k: np.zeros_like(v) for k, v in policy.parameters.items()}
        self.iteration = 0

    def _gradient(self, g, t, adv, target):
        policy, p = self.policy, self.policy.parameters
        hidden, logp, prob = policy.distribution(t.moves)
        ratio = np.exp(logp[t.action] - t.logp)
        cutoff = (adv > 0 and ratio > 1+self.clip) or (adv < 0 and ratio < 1-self.clip)
        grad_logits = np.zeros_like(prob)
        if not cutoff:
            grad_logits = adv * ratio * prob
            grad_logits[t.action] -= adv * ratio
        grad_logits += self.entropy * prob * (logp - prob @ logp)
        g["actor_out"] += hidden.T @ grad_logits
        back = grad_logits[:, None] * p["actor_out"] * (1-hidden**2)
        g["actor_w"] += t.moves.T @ back
        g["actor_b"] += back.sum(axis=0)
        hidden, value = policy._network("critic", t.state)
        error = float(value + p["critic_offset"][0] - target)
        dvalue = .5 * error  # value loss coefficient .5 on half-squared error
        g["critic_offset"][0] += dvalue
        g["critic_out"] += dvalue * hidden
        back = dvalue * p["critic_out"] * (1-hidden**2)
        g["critic_b"] += back
        g["critic_w"] += np.outer(t.state, back)
        return bool(cutoff), error * error

    def update(self, trajectories, epochs=4, batch_size=32, gamma=1., gae_lambda=.95):
        if epochs < 1 or batch_size < 1 or not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
            raise ValueError("invalid PPO update configuration")
        samples, advs = [], []
        for path, bootstrap in trajectories:
            samples.extend(path)
            advs.extend(advantages(path, bootstrap, gamma, gae_lambda))
        if not samples:
            raise ValueError("no transitions for PPO update")
        adv = np.asarray(advs)
        targets = adv + [t.value for t in samples]
        if adv.std() > 1e-8:
            adv = (adv - adv.mean()) / adv.std()
        clipped = error_sum = 0.
        for _ in range(epochs):
            indices = self.rng.permutation(len(samples))
            for start in range(0, len(indices), batch_size):
                group = indices[start:start+batch_size]
                grads = {k: np.zeros_like(v) for k, v in self.policy.parameters.items()}
                for i in group:
                    cut, error = self._gradient(grads, samples[i], adv[i], targets[i])
                    clipped += cut
                    error_sum += error
                self.iteration += 1
                norm = np.sqrt(sum(float((g*g).sum()) for g in grads.values()))
                divisor = max(len(group), norm / .5)
                for name, g in grads.items():
                    g /= divisor
                    self.m[name] = .9*self.m[name] + .1*g
                    self.v[name] = .999*self.v[name] + .001*g*g
                    mhat = self.m[name] / (1-.9**self.iteration)
                    vhat = self.v[name] / (1-.999**self.iteration)
                    self.policy.parameters[name] -= self.rate * mhat / (np.sqrt(vhat)+1e-8)
        count = epochs * len(samples)
        return dict(transitions=len(samples), clipped_fraction=clipped/count,
                    value_mse=error_sum/count)
