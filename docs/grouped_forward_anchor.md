# Local training-forward anchors for grouped GRPO

For a single-pass grouped update, the Core and the held Hybrid can take
their anchor from the same forward pass that produces the policy gradient.
This avoids the separate inference-mode pass. Enable it on all participants
using a shared config, keeping Monza's normal behavior checks enabled.

```yaml
train_backend: megatron_core
grpo_objective: decoupled
ppo_epochs: 1
recompute_logprobs: true
kl_coef: 0.0
megatron_grouped_forward_anchor: true
```

The new option is off by default. It affects grouped training only.
The preflight and ungrouped paths keep their existing behavior. Restart
the workers with a matching configuration after changing the option.
The grouped task carries the mode, and a mismatched updated worker rejects it.

For each active action let b denote the sampler log probability and c the
differentiable training log probability. Use a = stop_gradient(c) in the
existing decoupled objective. The policy ratio exp(c − a) evaluates to one
but has a nonzero derivative with respect to c. The existing independent
importance weight exp(a − b) still corrects for the behavior policy.
Malformed or missing behavior evidence remains an error.

Use this only where the anchor is intended to be local to a single update.
Inputs carrying a fixed anchor revision are rejected. Each replica anchors
its own installed revision. There is no cross-revision cache. Stochastic
training layers, different inference kernels or a different anchor revision
can change the gradient. Leave this option off for a frozen round anchor,
an explicitly shared old policy or an objective requiring a KL penalty.

Related implementation: [TRL GRPOTrainer](https://github.com/huggingface/trl/blob/b0a1799089721363981dd4014f90db51dd20e32b/trl/trainer/grpo_trainer.py#L3387-L3397)
also detaches current log probabilities when separate old scores are absent.
