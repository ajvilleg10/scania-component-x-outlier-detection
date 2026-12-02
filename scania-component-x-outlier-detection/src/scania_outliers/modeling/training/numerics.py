"""Fail closed on numerical instability; preserve ordinary gradient clipping."""
import torch

class NumericalTrialError(FloatingPointError):
    pass

def safe_clip_gradients(parameters, max_norm=5.0, *, recover_overflow=True):
    params=list(parameters)
    try:
        return torch.nn.utils.clip_grad_norm_(params,max_norm,error_if_nonfinite=True)
    except RuntimeError as exc:
        if 'non-finite' not in str(exc).lower():
            raise
        if not recover_overflow:
            raise NumericalTrialError("Nonfinite gradient norm; trial rejected") from exc
        # A float32 norm can overflow even when each gradient is finite.
        grads=[p.grad for p in params if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all().item() for g in grads):
            raise NumericalTrialError('Nonfinite gradients; trial rejected before optimizer step') from exc
        with torch.no_grad():
            norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach(),dtype=torch.float64) for g in grads]))
            if not torch.isfinite(norm).item():
                raise NumericalTrialError('Nonfinite gradient norm in float64') from exc
            scale=min(1.0,max_norm/(norm.item()+1e-6))
            for g in grads: g.mul_(scale)
        return norm
