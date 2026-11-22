from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from matretrodiff.utils.tensor_dataclass import TensorDataclassMixin

from .categorical import (
    broadcast_marginal,
    index_last_dim,
    sample_categorical,
    validate_marginal,
)
from .schedule import NoiseScheduleConfig, noise_schedule

EPS = 1e-30


@dataclass(frozen=True)
class USD3LossTerms(TensorDataclassMixin):
    ce_per_slot: torch.Tensor
    vlb_per_slot: torch.Tensor
    prior_per_slot: torch.Tensor


@dataclass(frozen=True)
class _SamplingStepCoefficients:
    model_time: torch.Tensor
    s: torch.Tensor
    alphabar_t: torch.Tensor
    mu_alpha: torch.Tensor
    mu: torch.Tensor
    gamma_numer: torch.Tensor


class DiscreteUSD3Scheduler:
    """USD3 categorical diffusion utilities.

    The forward kernel is
    `Q_t = alpha_t I + (1 - alpha_t) 1 m^T`, where `m` is the
    precursor marginal. Index 0 is treated exactly like every other class.

    `num_steps == 0` follows the USD3 reference convention for continuous
    time. The categorical state space is unchanged; only the time coordinate
    and loss branch differ.
    """

    def __init__(
        self,
        num_steps: int,
        num_classes: int,
        schedule_config: NoiseScheduleConfig | None = None,
        simplified_max_val: float = 1.0,
    ):
        if num_steps < 0:
            raise ValueError(f"num_steps must be non-negative, got {num_steps}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")
        self.num_steps = int(num_steps)
        self.num_classes = int(num_classes)
        self.schedule_config = schedule_config or NoiseScheduleConfig()
        self.simplified_max_val = float(simplified_max_val)

    @property
    def is_continuous(self) -> bool:
        return self.num_steps == 0

    @property
    def time_mode(self) -> str:
        return "continuous" if self.is_continuous else "discrete"

    @property
    def terminal_time(self) -> float:
        return 1.0 if self.is_continuous else float(self.num_steps)

    def model_time(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float()
        if self.is_continuous:
            return t
        return t / float(self.num_steps)

    @torch.no_grad()
    def alphabar_beta(
        self,
        t: torch.Tensor,
        s: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return noise_schedule(
            t_step=t,
            s_step=s,
            num_steps=self.num_steps,
            config=self.schedule_config,
        )

    def _marginal(
        self,
        marginal: torch.Tensor | None,
        x_shape: torch.Size | tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        validate: bool = True,
    ) -> torch.Tensor:
        values = broadcast_marginal(
            marginal=marginal,
            target_shape=x_shape,
            num_classes=self.num_classes,
            device=device,
            dtype=dtype,
        )
        if validate:
            validate_marginal(values, self.num_classes)
        return values

    @staticmethod
    def _time_view(
        values: torch.Tensor,
        target_dim: int,
    ) -> torch.Tensor:
        return values.view(-1, *([1] * (target_dim - 1)))

    @torch.no_grad()
    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        marginal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample `x_t` from `q(x_t | x_0)`.

        The noising branch samples from the marginal distribution, so the
        empty precursor can appear naturally whenever its marginal mass is
        non-zero.
        """

        if x_0.dim() < 2:
            raise ValueError("x_0 must have shape (batch, ...).")
        x_0 = x_0.long()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_t = self._time_view(alphabar_t, x_0.dim())
        m = self._marginal(
            marginal,
            x_0.shape,
            device=x_0.device,
            dtype=torch.float32,
        )
        noise = sample_categorical(m)
        keep = torch.rand(x_0.shape, device=x_0.device) < alphabar_t
        return torch.where(keep, x_0, noise)

    @torch.no_grad()
    def q_t0_prob(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        marginal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `q(x_t | x_0)` probabilities for every class."""

        x_0 = x_0.long()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_t = self._time_view(alphabar_t, x_0.dim() + 1)
        m = self._marginal(
            marginal,
            x_0.shape,
            device=x_0.device,
            dtype=torch.float32,
        )
        one_hot = F.one_hot(x_0, self.num_classes).to(m.dtype)
        return alphabar_t * one_hot + (1.0 - alphabar_t) * m

    @torch.no_grad()
    def _m_dot_xt(
        self,
        x_t: torch.Tensor,
        marginal: torch.Tensor | None = None,
        validate: bool = True,
    ) -> torch.Tensor:
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=torch.float32,
            validate=validate,
        )
        return index_last_dim(m, x_t.long())

    @staticmethod
    def _mu(
        alphabar_t: torch.Tensor,
        alphabar_s: torch.Tensor,
    ) -> torch.Tensor:
        return (1.0 - alphabar_s) / (1.0 - alphabar_t).clamp_min(EPS)

    @staticmethod
    def _mu_times_alphabar(
        alphabar_t: torch.Tensor,
        alphabar_s: torch.Tensor,
    ) -> torch.Tensor:
        denom = (alphabar_s - alphabar_s * alphabar_t).clamp_min(EPS)
        return (alphabar_t - alphabar_s * alphabar_t) / denom

    @torch.no_grad()
    def _lambda(
        self,
        alphabar_t: torch.Tensor,
        alphabar_s: torch.Tensor,
        x_t: torch.Tensor,
        marginal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        alpha_t_s = alphabar_t / alphabar_s.clamp_min(EPS)
        m_dot_xt = self._m_dot_xt(x_t, marginal)
        numerator = (1.0 - alphabar_s) * (1.0 - alpha_t_s) * m_dot_xt
        denom = alphabar_t + (1.0 - alphabar_t) * m_dot_xt
        return numerator / denom.clamp_min(EPS)

    @torch.no_grad()
    def _gamma_coef(
        self,
        alphabar_t: torch.Tensor,
        alphabar_s: torch.Tensor,
        x_t: torch.Tensor,
        marginal: torch.Tensor | None = None,
        validate_marginal_probs: bool = True,
    ) -> torch.Tensor:
        m_dot_xt = self._m_dot_xt(
            x_t,
            marginal,
            validate=validate_marginal_probs,
        )
        coef = self._mu_times_alphabar(alphabar_t, alphabar_s)
        coef = coef * (alphabar_s - alphabar_t)
        denom = alphabar_t + (1.0 - alphabar_t) * m_dot_xt
        return coef / denom.clamp_min(EPS)

    @torch.no_grad()
    def q_s_t0_prob(
        self,
        x_t: torch.Tensor,
        x_0: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        marginal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `q(x_s | x_t, x_0)` for `0 < s < t`."""

        x_t = x_t.long()
        x_0 = x_0.long()
        shape_dim = x_0.dim()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_s, _ = self.alphabar_beta(s)
        alphabar_t = self._time_view(alphabar_t, shape_dim)
        alphabar_s = self._time_view(alphabar_s, shape_dim)
        mu_alpha = self._mu_times_alphabar(alphabar_t, alphabar_s)
        mu = self._mu(alphabar_t, alphabar_s)
        lambda_t_s = self._lambda(
            alphabar_t,
            alphabar_s,
            x_t,
            marginal,
        )
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=torch.float32,
        )
        x_t_hot = F.one_hot(x_t, self.num_classes).to(m.dtype)
        x_0_hot = F.one_hot(x_0, self.num_classes).to(m.dtype)
        prob_eq = lambda_t_s.unsqueeze(-1) * m
        prob_eq = prob_eq + (1.0 - lambda_t_s).unsqueeze(-1) * x_t_hot
        prob_neq = (mu - mu_alpha).unsqueeze(-1) * m
        prob_neq = prob_neq + mu_alpha.unsqueeze(-1) * x_t_hot
        prob_neq = prob_neq + (1.0 - mu).unsqueeze(-1) * x_0_hot
        return torch.where((x_t == x_0).unsqueeze(-1), prob_eq, prob_neq)

    def p_s_t_logprob(
        self,
        pred_logprob: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        marginal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `p_theta(x_s | x_t)` log probabilities."""

        x_t = x_t.long()
        shape_dim = x_t.dim()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_s, _ = self.alphabar_beta(s)
        alphabar_t = self._time_view(alphabar_t, shape_dim)
        alphabar_s = self._time_view(alphabar_s, shape_dim)
        mu_alpha = self._mu_times_alphabar(alphabar_t, alphabar_s)
        mu = self._mu(alphabar_t, alphabar_s)
        pred_prob_at_xt = index_last_dim(pred_logprob, x_t).exp()
        gamma = self._gamma_coef(
            alphabar_t,
            alphabar_s,
            x_t,
            marginal,
        )
        gamma = gamma * pred_prob_at_xt
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_logprob.dtype,
        )
        x_t_hot = F.one_hot(x_t, self.num_classes).to(pred_logprob.dtype)
        logterm1 = pred_logprob + (1.0 - mu).clamp_min(EPS).log().unsqueeze(-1)
        probterm2 = (mu - mu_alpha - gamma).unsqueeze(-1) * m
        probterm2 = probterm2 + (gamma + mu_alpha).unsqueeze(-1) * x_t_hot
        return torch.logaddexp(logterm1, probterm2.clamp_min(EPS).log())

    def p_s_t_prob(
        self,
        pred_prob: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        marginal: torch.Tensor | None = None,
        validate_marginal_probs: bool = True,
    ) -> torch.Tensor:
        """Return `p_theta(x_s | x_t)` probabilities for sampling."""

        x_t = x_t.long()
        shape_dim = x_t.dim()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_s, _ = self.alphabar_beta(s)
        alphabar_t = self._time_view(alphabar_t, shape_dim)
        alphabar_s = self._time_view(alphabar_s, shape_dim)
        mu_alpha = self._mu_times_alphabar(alphabar_t, alphabar_s)
        mu = self._mu(alphabar_t, alphabar_s)
        pred_prob_at_xt = index_last_dim(pred_prob, x_t)
        gamma = self._gamma_coef(
            alphabar_t,
            alphabar_s,
            x_t,
            marginal,
            validate_marginal_probs=validate_marginal_probs,
        )
        gamma = gamma * pred_prob_at_xt
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_prob.dtype,
            validate=validate_marginal_probs,
        )
        prob = (1.0 - mu).unsqueeze(-1) * pred_prob
        probterm2 = (mu - mu_alpha - gamma).unsqueeze(-1) * m
        probterm2 = probterm2.scatter_add(
            dim=-1,
            index=x_t.unsqueeze(-1),
            src=(gamma + mu_alpha).unsqueeze(-1),
        )
        return prob + probterm2.clamp_min(EPS)

    def _p_s_t_prob_from_coefficients(
        self,
        pred_prob: torch.Tensor,
        x_t: torch.Tensor,
        coeffs: _SamplingStepCoefficients,
        marginal: torch.Tensor | None = None,
        validate_marginal_probs: bool = True,
    ) -> torch.Tensor:
        """Return sampling probabilities from precomputed step coefficients."""

        x_t = x_t.long()
        pred_prob_at_xt = index_last_dim(pred_prob, x_t)
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_prob.dtype,
            validate=validate_marginal_probs,
        )
        m_dot_xt = index_last_dim(m, x_t)
        denom = coeffs.alphabar_t + (1.0 - coeffs.alphabar_t) * m_dot_xt
        gamma = coeffs.gamma_numer / denom.clamp_min(EPS)
        gamma = gamma * pred_prob_at_xt
        prob = (1.0 - coeffs.mu).unsqueeze(-1) * pred_prob
        probterm2 = (coeffs.mu - coeffs.mu_alpha - gamma).unsqueeze(-1) * m
        probterm2 = probterm2.scatter_add(
            dim=-1,
            index=x_t.unsqueeze(-1),
            src=(gamma + coeffs.mu_alpha).unsqueeze(-1),
        )
        return prob + probterm2.clamp_min(EPS)

    def p_s_t0_delta(
        self,
        pred_prob: torch.Tensor,
        x_t: torch.Tensor,
        x_0: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        marginal: torch.Tensor | None = None,
        max_val: float | None = None,
    ) -> torch.Tensor:
        """Return USD3 simplified VLB delta before the dropped coefficient."""

        x_t = x_t.long()
        x_0 = x_0.long()
        shape_dim = x_t.dim()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_s, _ = self.alphabar_beta(s)
        alphabar_t = self._time_view(alphabar_t, shape_dim)
        alphabar_s = self._time_view(alphabar_s, shape_dim)
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_prob.dtype,
        )
        f_minus_x0 = pred_prob - F.one_hot(
            x_0,
            self.num_classes,
        ).to(pred_prob.dtype)
        x_t_minus_m = F.one_hot(
            x_t,
            self.num_classes,
        ).to(pred_prob.dtype) - m
        m_dot_xt = index_last_dim(m, x_t)
        phi = (1.0 - alphabar_s) * alphabar_t / alphabar_s.clamp_min(EPS)
        denom = alphabar_t + (1.0 - alphabar_t) * m_dot_xt
        phi = phi / denom.clamp_min(EPS)
        clip_value = self.simplified_max_val if max_val is None else max_val
        phi = torch.clip(phi, max=float(clip_value))
        delta_at_xt = index_last_dim(f_minus_x0, x_t)
        return f_minus_x0 + (
            phi * delta_at_xt
        ).unsqueeze(-1) * x_t_minus_m

    def _continuous_gt_inner(
        self,
        pred_prob: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        marginal: torch.Tensor | None = None,
        coef: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_t = x_t.long()
        alphabar_t, beta_t = self.alphabar_beta(t)
        alphabar_t = self._time_view(alphabar_t, x_t.dim())
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_prob.dtype,
        )
        pred_at_xt = index_last_dim(pred_prob, x_t)
        m_at_xt = index_last_dim(m, x_t)
        denom = alphabar_t + (1.0 - alphabar_t) * m_at_xt
        term1 = float(coef) - alphabar_t * pred_at_xt / denom.clamp_min(EPS)
        term1 = term1.unsqueeze(-1) * m
        term2 = (
            alphabar_t / (1.0 - alphabar_t).clamp_min(EPS)
        ).unsqueeze(-1) * pred_prob
        inside = term1 + term2
        inside = inside.scatter(
            dim=-1,
            index=x_t.unsqueeze(-1),
            src=torch.ones_like(x_t, dtype=inside.dtype).unsqueeze(-1),
        )
        return inside, beta_t

    def _continuous_log_gt_inner(
        self,
        pred_logprob: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        marginal: torch.Tensor | None = None,
        coef: float = 1.0,
    ) -> torch.Tensor:
        x_t = x_t.long()
        alphabar_t, _ = self.alphabar_beta(t)
        alphabar_t = self._time_view(alphabar_t, x_t.dim())
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_logprob.dtype,
        )
        pred_at_xt = index_last_dim(pred_logprob, x_t).exp()
        m_at_xt = index_last_dim(m, x_t)
        denom = alphabar_t + (1.0 - alphabar_t) * m_at_xt
        term1 = float(coef) - alphabar_t * pred_at_xt / denom.clamp_min(EPS)
        logterm1 = (term1.unsqueeze(-1) * m).clamp_min(EPS).log()
        logterm2 = (
            alphabar_t.clamp_min(EPS).log()
            - (1.0 - alphabar_t).clamp_min(EPS).log()
        ).unsqueeze(-1) + pred_logprob
        log_inner = torch.logaddexp(logterm1, logterm2)
        return log_inner.scatter(
            dim=-1,
            index=x_t.unsqueeze(-1),
            src=torch.zeros_like(x_t, dtype=log_inner.dtype).unsqueeze(-1),
        )

    def continuous_loss_terms(
        self,
        logits: torch.Tensor,
        x_t: torch.Tensor,
        x_0: torch.Tensor,
        t: torch.Tensor,
        marginal: torch.Tensor | None = None,
        simplified_vlb: bool = False,
    ) -> USD3LossTerms:
        """Compute USD3 continuous-time CE and CTMC-VLB per slot."""

        x_t = x_t.long()
        x_0 = x_0.long()
        pred_prob = F.softmax(logits, dim=-1)
        pred_logprob = F.log_softmax(logits, dim=-1)
        ce_per_slot = -index_last_dim(pred_logprob, x_0)
        m = self._marginal(
            marginal,
            x_t.shape,
            device=x_t.device,
            dtype=pred_prob.dtype,
        )
        inside_gt, beta_t = self._continuous_gt_inner(
            pred_prob,
            x_t=x_t,
            t=t,
            marginal=m,
            coef=1.0,
        )
        beta_t = self._time_view(beta_t, x_t.dim())
        if simplified_vlb:
            beta_t = torch.clip(beta_t, max=1.0)
        vlb_term1 = beta_t * inside_gt.sum(dim=-1)

        log_inside_gt = self._continuous_log_gt_inner(
            pred_logprob,
            x_t=x_t,
            t=t,
            marginal=m,
            coef=1.0,
        )
        qt0_prob = self.q_t0_prob(x_0, t, marginal=m)
        qt0_at_xt = index_last_dim(qt0_prob, x_t).unsqueeze(-1)
        qt0_ratio = qt0_prob / qt0_at_xt.clamp_min(EPS)
        qt0_ratio = qt0_ratio.scatter(
            dim=-1,
            index=x_t.unsqueeze(-1),
            src=torch.zeros_like(x_t, dtype=qt0_ratio.dtype).unsqueeze(-1),
        )
        rt_zt_given_any = (
            beta_t * index_last_dim(m, x_t)
        ).unsqueeze(-1)
        vlb_term2 = -(qt0_ratio * rt_zt_given_any * log_inside_gt).sum(dim=-1)
        prior_per_slot = torch.zeros_like(ce_per_slot)
        return USD3LossTerms(
            ce_per_slot=ce_per_slot,
            vlb_per_slot=vlb_term1 + vlb_term2,
            prior_per_slot=prior_per_slot,
        )

    @torch.no_grad()
    def prior_at_t(
        self,
        x_0: torch.Tensor,
        marginal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_continuous:
            raise RuntimeError("prior_at_t is only defined for discrete time.")
        batch_size = x_0.size(0)
        t = torch.full(
            (batch_size,),
            float(self.num_steps),
            device=x_0.device,
        )
        q_prob = self.q_t0_prob(x_0, t, marginal)
        p_prob = self._marginal(
            marginal,
            x_0.shape,
            device=x_0.device,
            dtype=q_prob.dtype,
        )
        return F.kl_div(
            p_prob.clamp_min(EPS).log(),
            q_prob,
            reduction="none",
        ).sum(-1)

    def loss_terms(
        self,
        logits: torch.Tensor,
        x_t: torch.Tensor,
        x_0: torch.Tensor,
        t: torch.Tensor,
        marginal: torch.Tensor | None = None,
        simplified_vlb: bool = False,
    ) -> USD3LossTerms:
        """Compute USD3 CE and VLB per slot."""

        if logits.shape[:-1] != x_t.shape or x_t.shape != x_0.shape:
            raise ValueError(
                "logits, x_t, and x_0 shapes must align: "
                f"{tuple(logits.shape)}, {tuple(x_t.shape)}, "
                f"{tuple(x_0.shape)}"
            )
        if logits.size(-1) != self.num_classes:
            raise ValueError(
                "logits class dimension must match scheduler num_classes: "
                f"{logits.size(-1)} != {self.num_classes}"
            )
        x_t = x_t.long()
        x_0 = x_0.long()
        if self.is_continuous:
            return self.continuous_loss_terms(
                logits=logits,
                x_t=x_t,
                x_0=x_0,
                t=t,
                marginal=marginal,
                simplified_vlb=simplified_vlb,
            )
        pred_logprob = F.log_softmax(logits, dim=-1)
        ce_per_slot = -index_last_dim(pred_logprob, x_0)
        s = t - 1
        if simplified_vlb:
            delta = self.p_s_t0_delta(
                pred_logprob.exp(),
                x_t=x_t,
                x_0=x_0,
                t=t,
                s=s,
                marginal=marginal,
            )
            vlb_per_slot = (delta ** 2).sum(dim=-1)
        else:
            ps_logprob = self.p_s_t_logprob(
                pred_logprob,
                x_t=x_t,
                t=t,
                s=s,
                marginal=marginal,
            )
            qs_prob = self.q_s_t0_prob(
                x_t=x_t,
                x_0=x_0,
                t=t,
                s=s,
                marginal=marginal,
            )
            vlb_per_slot = F.kl_div(
                ps_logprob,
                qs_prob,
                reduction="none",
            ).sum(-1)
        t1_mask = self._time_view((t == 1).float(), x_0.dim())
        vlb_per_slot = t1_mask * ce_per_slot + (1.0 - t1_mask) * vlb_per_slot
        prior_per_slot = self.prior_at_t(x_0, marginal) / self.num_steps
        vlb_per_slot = vlb_per_slot + prior_per_slot
        return USD3LossTerms(
            ce_per_slot=ce_per_slot,
            vlb_per_slot=vlb_per_slot,
            prior_per_slot=prior_per_slot,
        )

    @torch.no_grad()
    def sample_initial(
        self,
        sample_shape: tuple[int, ...] | torch.Size,
        marginal: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Sample `x_T` from the stationary marginal."""

        if device is None:
            if marginal is not None:
                device = marginal.device
            else:
                device = torch.device("cpu")
        shape = tuple(sample_shape)
        m = self._marginal(
            marginal,
            shape,
            device=device,
            dtype=torch.float32,
        )
        return sample_categorical(m)

    @torch.no_grad()
    def sample_step(
        self,
        denoising_fn,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        marginal: torch.Tensor | None = None,
        conditional_mask: torch.Tensor | None = None,
        conditional_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample one reverse step from `t` to `s`.

        `denoising_fn(x_t, normalized_t)` must return logits for
        `p_theta(x_0 | x_t)` with shape `x_t.shape + (num_classes,)`.
        """

        model_time = self.model_time(t)
        logits = denoising_fn(x_t, model_time)
        pred_prob = F.softmax(logits, dim=-1)
        step_prob = self.p_s_t_prob(
            pred_prob,
            x_t=x_t,
            t=t,
            s=s,
            marginal=marginal,
            validate_marginal_probs=False,
        )
        final_mask = self._time_view((s == 0).bool(), x_t.dim() + 1)
        step_prob = torch.where(final_mask, pred_prob, step_prob)
        x_s = sample_categorical(step_prob)
        x_s = self._apply_condition(
            x_s,
            conditional_mask,
            conditional_input if conditional_input is not None else x_t,
        )
        return x_s

    def _sample_step_precomputed(
        self,
        denoising_fn,
        x_t: torch.Tensor,
        coeffs: _SamplingStepCoefficients,
        marginal: torch.Tensor | None = None,
        conditional_mask: torch.Tensor | None = None,
        conditional_input: torch.Tensor | None = None,
        is_final_step: bool = False,
    ) -> torch.Tensor:
        logits = denoising_fn(x_t, coeffs.model_time.expand(x_t.size(0)))
        pred_prob = F.softmax(logits, dim=-1)
        if is_final_step:
            step_prob = pred_prob
        else:
            step_prob = self._p_s_t_prob_from_coefficients(
                pred_prob,
                x_t=x_t,
                coeffs=coeffs,
                marginal=marginal,
                validate_marginal_probs=False,
            )
        x_s = sample_categorical(step_prob)
        x_s = self._apply_condition(
            x_s,
            conditional_mask,
            conditional_input if conditional_input is not None else x_t,
        )
        return x_s

    @staticmethod
    def _apply_condition(
        values: torch.Tensor,
        conditional_mask: torch.Tensor | None,
        conditional_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if conditional_mask is None:
            return values
        if conditional_input is None:
            raise ValueError(
                "conditional_input is required with conditional_mask."
            )
        mask = conditional_mask.to(device=values.device, dtype=torch.bool)
        if mask.shape != values.shape:
            raise ValueError(
                "conditional_mask must match sample shape: "
                f"{tuple(mask.shape)} != {tuple(values.shape)}"
            )
        condition = conditional_input.to(
            device=values.device,
            dtype=values.dtype,
        )
        if condition.shape != values.shape:
            raise ValueError(
                "conditional_input must match sample shape: "
                f"{tuple(condition.shape)} != {tuple(values.shape)}"
            )
        return torch.where(mask, condition, values)

    @torch.no_grad()
    def sample(
        self,
        denoising_fn,
        sample_shape: tuple[int, ...] | torch.Size,
        marginal: torch.Tensor | None = None,
        num_backward_steps: int | None = None,
        device: torch.device | None = None,
        conditional_mask: torch.Tensor | None = None,
        conditional_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample indices from `x_T` to `x_0` with USD3 reverse steps."""

        if self.is_continuous and num_backward_steps is None:
            raise ValueError(
                "num_backward_steps is required for continuous-time sampling."
            )
        steps = (
            int(self.num_steps)
            if num_backward_steps is None
            else int(num_backward_steps)
        )
        if steps <= 0:
            raise ValueError(f"num_backward_steps must be positive: {steps}")
        x_t = self.sample_initial(sample_shape, marginal, device)
        x_t = self._apply_condition(x_t, conditional_mask, conditional_input)
        ts = torch.linspace(
            self.terminal_time,
            0.0,
            steps + 1,
            device=x_t.device,
        )
        alphabar_points, _ = self.alphabar_beta(ts)
        mu_alpha = self._mu_times_alphabar(
            alphabar_points[:-1],
            alphabar_points[1:],
        )
        mu = self._mu(alphabar_points[:-1], alphabar_points[1:])
        gamma_numer = mu_alpha * (alphabar_points[1:] - alphabar_points[:-1])
        model_times = self.model_time(ts[:-1])
        for idx in range(steps):
            is_final_step = idx == steps - 1
            coeffs = _SamplingStepCoefficients(
                model_time=model_times[idx],
                s=ts[idx + 1],
                alphabar_t=alphabar_points[idx],
                mu_alpha=mu_alpha[idx],
                mu=mu[idx],
                gamma_numer=gamma_numer[idx],
            )
            x_t = self._sample_step_precomputed(
                denoising_fn=denoising_fn,
                x_t=x_t,
                coeffs=coeffs,
                marginal=marginal,
                conditional_mask=conditional_mask,
                conditional_input=conditional_input,
                is_final_step=is_final_step,
            )
        return x_t
