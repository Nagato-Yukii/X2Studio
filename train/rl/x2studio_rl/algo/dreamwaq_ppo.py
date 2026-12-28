"""DreamWaQ context encoder and joint PPO/VAE update for X2 Ultra."""

from itertools import chain

import torch
from torch import nn
from torch.nn import functional as F

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP


class _ContextPolicy(nn.Module):
    """RSL-RL's native as_onnx() calls forward with only the flat history."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.encoder = MLP(410, 64, [128], "elu", last_activation="elu")
        self.mean_latent = nn.Linear(64, 16)
        self.logvar_latent = nn.Linear(64, 16)
        self.mean_vel = nn.Linear(64, 3)
        self.logvar_vel = nn.Linear(64, 3)

    def sample(self, history):
        h = self.encoder(history)
        mu = self.mean_latent(h)
        logvar = self.logvar_latent(h).clamp(-10, 10)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        vel = self.mean_vel(h)
        vel = vel + (0.5 * self.logvar_vel(h).clamp(-10, 10)).exp() * torch.randn_like(vel)
        return torch.cat((vel, z), dim=-1), mu, logvar

    def forward(self, history: torch.Tensor, stochastic: bool = False):
        if stochastic:
            code, _, _ = self.sample(history)
        else:
            h = self.encoder(history)
            code = torch.cat((self.mean_vel(h), self.mean_latent(h)), dim=-1)
        return self.actor(torch.cat((code, history[..., -82:]), dim=-1))


class DreamWaQActorModel(MLPModel):
    def _get_latent_dim(self):
        return 19 + 82

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 410:
            raise ValueError("DreamWaQ requires five consecutive 82-element policy frames.")
        self.mlp = _ContextPolicy(self.mlp)
        self.decoder = MLP(19, 82, [64, 128], "elu")

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        mean = self.mlp(obs["policy"], False)
        if not stochastic_output:
            return mean
        self.distribution.update(torch.nan_to_num(mean, nan=0.0, posinf=1e6, neginf=-1e6))
        return self.distribution.sample()

    def autoencoder_loss(self, obs, beta=1.0):
        # The reference draws an independent sample and supervises it at the current step.
        history = obs["policy"]
        code, mu, logvar = self.mlp.sample(history)
        velocity = F.mse_loss(code[:, :3], obs["critic"][:, 82:85])
        decoder_input = torch.cat((code[:, :3].detach(), code[:, 3:]), dim=-1)
        reconstruction = F.mse_loss(self.decoder(decoder_input), history[:, -82:])
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        return velocity + reconstruction + beta * kl


class DreamWaQPPO(PPO):
    """Use native rollouts and GAE, then jointly optimize actor, critic and encoder."""

    @torch.no_grad()
    def _adapt_lr(self, old_params):
        old_mu, old_std = old_params
        mu, std = self.actor.output_distribution_params
        kl = torch.log(std / old_std + 1e-5) + (old_std.square() + (old_mu - mu).square()) / (2 * std.square()) - 0.5
        kl_mean = kl.sum(dim=-1).mean().item()
        if kl_mean > 2 * self.desired_kl:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0 < kl_mean < self.desired_kl / 2:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def update(self):
        totals = torch.zeros(4, device=self.device)
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            obs = batch.observations
            self.actor(obs, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(obs)
            if self.schedule == "adaptive" and self.desired_kl is not None:
                self._adapt_lr(batch.old_distribution_params)

            ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
            clipped_ratio = ratio.clamp(1 - self.clip_param, 1 + self.clip_param)
            advantage = batch.advantages.squeeze(-1)
            surrogate = -torch.minimum(advantage * ratio, advantage * clipped_ratio).mean()
            value_error = (values - batch.returns).square()
            if self.use_clipped_value_loss:
                clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_error = torch.maximum(value_error, (clipped - batch.returns).square())
            value = value_error.mean()
            entropy = -self.actor.output_entropy.mean()
            vae = self.actor.autoencoder_loss(obs) / self.num_mini_batches
            loss = surrogate + self.value_loss_coef * value + self.entropy_coef * entropy + vae

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(chain(self.actor.parameters(), self.critic.parameters()), self.max_grad_norm)
            self.optimizer.step()
            totals += torch.stack((value, surrogate, entropy, vae)).detach()

        self.storage.clear()
        means = totals / (self.num_learning_epochs * self.num_mini_batches)
        losses = dict(zip(("value", "surrogate", "entropy", "autoencoder"), means.tolist()))
        return losses, {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
        }
