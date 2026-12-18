"""Compact regime-age state-space research reference."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MCRESSM(nn.Module):
    def __init__(self, weather_dim, regimes=6, hidden=16, max_age=168, max_lag=6):
        super().__init__()
        self.k, self.h, self.age, self.lag = regimes, hidden, max_age, max_lag
        self.register_buffer("burden", F.normalize(torch.tensor([2., 2., 1., 1., 1., 1.]), dim=0))
        self.register_buffer("ages", torch.log1p(torch.arange(1, max_age + 1).float()))
        self.prototype = nn.Parameter(torch.randn(regimes, 6) * .1)
        self.residual = nn.Parameter(torch.randn(regimes, 6, hidden - 2) * .1)
        self.skew = nn.Parameter(torch.randn(regimes, hidden, hidden) * .02)
        self.scale = nn.Parameter(torch.zeros(regimes, 6))
        self.factor = nn.Parameter(torch.randn(regimes, 6, 2) * .05)
        self.distance = nn.Parameter(torch.zeros(regimes))
        self.alignment = nn.Parameter(torch.zeros(regimes))
        self.coupling = nn.Parameter(torch.zeros(regimes, hidden))
        self.weather = nn.Linear(weather_dim, regimes * (2 * hidden + 1))
        self.hazard_age = nn.Parameter(torch.zeros(regimes, 3))
        self.hazard_state = nn.Parameter(torch.zeros(regimes, hidden))
        self.route = nn.Parameter(torch.zeros(regimes, regimes))
        self.destination = nn.Linear(hidden + weather_dim + regimes, regimes)
        self.edge = nn.Linear(2 * weather_dim, regimes)
        self.encoder = nn.GRUCell(18 + weather_dim, hidden)
        self.evidence = nn.Linear(hidden, regimes + hidden)

    def initial_state(self, n, device):
        h = torch.zeros(n, self.h, device=device)
        p = torch.zeros(n, self.k, self.age, device=device)
        p[:, :, 0] = 1 / self.k
        return p, h, h.clone(), torch.zeros(n, 6, device=device), h.unsqueeze(0).repeat(self.lag, 1, 1)

    def emission(self, state):
        proj = torch.eye(6, device=state.device) - self.burden.outer(self.burden)
        return (self.prototype @ proj)[None] + state[..., :1] * self.burden + torch.einsum(
            "kpd,nkd->nkp", proj @ self.residual, state[..., 2:]
        )

    def step(self, state, weather, xy, wind, observation):
        p, h, encoded, gap, history = state
        n = h.shape[0]
        delta = xy[:, None] - xy[None, :]
        dist = delta.norm(dim=-1)
        unit = F.normalize(delta, dim=-1)
        alignment = (unit * F.normalize(wind, dim=-1)[None]).sum(-1)
        context = torch.cat((weather[:, None].expand(-1, n, -1), weather[None].expand(n, -1, -1)), dim=-1)
        scores = -dist[..., None] / (1 + 20 * F.softplus(self.distance)) + alignment[..., None] * F.softplus(self.alignment) + self.edge(context)
        diagonal = torch.eye(n, dtype=torch.bool, device=h.device)
        weights = scores.masked_fill(diagonal[..., None], -1e6).softmax(dim=1)
        weights = weights.masked_fill(diagonal[..., None], 0)
        lag = (dist / 15).long().clamp(0, self.lag - 1)
        neighbor = history[self.lag - 1 - lag, torch.arange(n, device=h.device)]
        message = torch.einsum("ijk,ijd->ikd", weights, neighbor)
        damping, force, exit_context = self.weather(weather).reshape(n, self.k, -1).split((self.h, self.h, 1), dim=-1)
        skew = self.skew - self.skew.transpose(-1, -2)
        def dynamics(x):
            return (torch.einsum("nki,kij->nkj", x, skew)
                    - (.02 + .5 * torch.sigmoid(damping)) * x
                    + force.tanh() + .1 * self.coupling.sigmoid() * (message - weights.sum(1)[..., None] * x))
        old = h[:, None].expand(-1, self.k, -1)
        slope = dynamics(old)
        predicted = old + .5 * (slope + dynamics(old + slope))
        age_basis = torch.stack((torch.ones_like(self.ages), self.ages, self.ages.square()))
        hazard = torch.sigmoid(self.hazard_age @ age_basis + exit_context + (predicted * self.hazard_state).sum(-1, keepdim=True))
        regime_mass = p.sum(-1)
        neighborhood = weights.mean(-1) @ regime_mass
        destination = self.destination(torch.cat((predicted, weather[:, None].expand(-1, self.k, -1), neighborhood[:, None].expand(-1, self.k, -1)), dim=-1))
        route = (self.route + destination).masked_fill(torch.eye(self.k, device=h.device, dtype=torch.bool), -1e6).softmax(-1)
        stay = p * (1 - hazard)
        switch = torch.einsum("nk,nkl->nl", (p * hazard).sum(-1), route)
        prior = torch.cat((switch[..., None], stay[..., :-2], stay[..., -2:].sum(-1, keepdim=True)), dim=-1)
        forecast = (prior.sum(-1)[..., None] * self.emission(predicted)).sum(1)
        mask = observation.isfinite()
        clean = observation.nan_to_num()
        gap = (gap + 1) * (~mask)
        available = mask.any(-1, keepdim=True)
        encoded = self.encoder(torch.cat((clean, mask.float(), torch.log1p(gap), weather), dim=-1), encoded)
        evidence, correction = self.evidence(encoded).split((self.k, self.h), dim=-1)
        posterior = torch.softmax((prior.clamp_min(1e-20).log() + evidence[..., None] * available[..., None]).flatten(1), dim=-1).reshape_as(prior)
        posterior = torch.where(available[..., None], posterior, prior)
        mass = posterior.sum(-1)
        h = (mass[..., None] * predicted).sum(1) + .1 * correction * available
        means = self.emission(h[:, None].expand(-1, self.k, -1))
        covariance = torch.diag_embed(self.scale.exp()) + self.factor @ self.factor.transpose(-1, -2)
        cov = covariance[None] * mask[:, None, :, None] * mask[:, None, None, :] + torch.diag_embed((~mask).float())[:, None]
        error = (means - clean[:, None]) * mask[:, None]
        mahal = (error * torch.linalg.solve(cov, error.unsqueeze(-1)).squeeze(-1)).sum(-1)
        count = mask.sum(-1, keepdim=True).float()
        nu = 5.
        nll = (torch.lgamma(torch.full_like(count, nu / 2)) - torch.lgamma((nu + count) / 2)
               + .5 * count * math.log(nu * math.pi) + .5 * torch.linalg.slogdet(cov).logabsdet
               + .5 * (nu + count) * torch.log1p(mahal / nu))
        loss = (mass * nll).sum(-1).mean()
        if mask.any():
            loss = loss + .2 * F.smooth_l1_loss(forecast[mask], clean[mask])
        complete = mask.all(-1)
        if complete.any():
            burden = clean[complete] @ self.burden / self.burden.sum()
            loss = loss + .1 * F.smooth_l1_loss(h[complete, 0], burden)
        history = torch.cat((history[1:], h.unsqueeze(0)), dim=0)
        return (posterior, h, encoded, gap, history), forecast, loss
