from __future__ import annotations
from typing import Callable, Optional
import torch

class FGM:
    """Fast Gradient Method adversarial perturbation on node features."""

    def __init__(self, epsilon: float = 1e-1):
        self.epsilon = epsilon
        self.backup: Optional[torch.Tensor] = None

    def attack(self, x: torch.Tensor) -> torch.Tensor:
        if x.grad is None:
            raise RuntimeError("FGM requires gradients on input features")

        self.backup = x.detach().clone()
        d = x.grad.data
        norm = torch.norm(d, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        perturb = self.epsilon * d / norm
        return x + perturb

    def restore(self) -> Optional[torch.Tensor]:
        if self.backup is None:
            return None
        orig = self.backup
        self.backup = None
        return orig

class PGD:
    """
    Projected Gradient Descent for node features on node-classification task.

    attack(x, loss_fn, forward_fn, mask, labels)
    - x: original features (tensor, requires_grad not necessary)
    - loss_fn: loss function taking (logits_masked, labels_masked)
    - forward_fn: callable forward_fn(x_adv) -> logits_all_nodes [N_nodes, num_classes]
      IMPORTANT: forward_fn must use x_adv in the model input so gradients flow to x_adv.
    - mask: boolean mask tensor selecting nodes to compute loss on (shape [N_nodes])
    - labels: labels corresponding to mask (shape [num_masked_nodes])
    """

    def __init__(self, epsilon: float = 1e-1, alpha: float = 5e-2, steps: int = 3):
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps

    def attack(
        self,
        x: torch.Tensor,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        # start from a detached clone
        x_adv = x.detach().clone().requires_grad_(True)
        center = x.detach()

        for _ in range(self.steps):
            # forward_fn must return logits for ALL nodes and must use x_adv so grad connects
            logits_all = forward_fn(x_adv)
            logits_masked = logits_all[mask]
            loss = loss_fn(logits_masked, labels)

            # clear grads on x_adv (defensive)
            if x_adv.grad is not None:
                x_adv.grad.zero_()

            loss.backward(retain_graph=True)
            grad = x_adv.grad

            if grad is None:
                raise RuntimeError(
                    "PGD: x_adv.grad is None. Ensure forward_fn uses x_adv as model input "
                    "(e.g., set x_dict_local['news']=x_adv before calling model)."
                )

            with torch.no_grad():
                norm = torch.norm(grad, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                x_adv = x_adv + self.alpha * grad / norm

                # project to epsilon-ball
                delta = torch.clamp(x_adv - center, min=-self.epsilon, max=self.epsilon)
                x_adv = (center + delta).detach().requires_grad_(True)

        return x_adv