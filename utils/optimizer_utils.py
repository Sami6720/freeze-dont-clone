import flax
import flax.core
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from typing import Any, Dict, Optional, Tuple


def tree_l2_norm(tree: Any) -> jnp.ndarray:
    """Compute the L2 norm of a pytree of arrays."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array(0.0)
    return jnp.sqrt(sum([jnp.sum(jnp.square(x)) for x in leaves]))


def tree_dot(tree1: Any, tree2: Any) -> jnp.ndarray:
    """Compute the dot product between two pytrees of arrays."""
    leaves1 = jax.tree_util.tree_leaves(tree1)
    leaves2 = jax.tree_util.tree_leaves(tree2)
    if not leaves1 or not leaves2:
        return jnp.array(0.0)
    return sum([jnp.sum(x * y) for x, y in zip(leaves1, leaves2)])


def tree_cosine_sim(tree1: Any, tree2: Any, eps: float = 1e-8) -> jnp.ndarray:
    """Compute cosine similarity between two pytrees."""
    dot = tree_dot(tree1, tree2)
    norm1 = tree_l2_norm(tree1)
    norm2 = tree_l2_norm(tree2)
    return dot / (norm1 * norm2 + eps)


def tree_mean(tree: Any) -> jnp.ndarray:
    """Compute the mean element value across all leaves in a pytree."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array(0.0)
    total_sum = sum([jnp.sum(x) for x in leaves])
    total_count = sum([x.size for x in leaves])
    return total_sum / jnp.maximum(total_count, 1)


def tree_sub(tree1: Any, tree2: Any) -> Any:
    """Compute tree1 - tree2."""
    if tree1 is None or tree2 is None:
        return None
    return jax.tree_util.tree_map(lambda x, y: x - y, tree1, tree2)


def tree_effective_lr(nu: Any, lr: float, eps: float = 1e-8) -> jnp.ndarray:
    """Compute the average element-wise effective learning rate: lr / (sqrt(nu) + eps)."""
    leaves = jax.tree_util.tree_leaves(nu)
    if not leaves:
        return jnp.array(lr)
    total_sum = sum([jnp.sum(lr / (jnp.sqrt(x) + eps)) for x in leaves])
    total_count = sum([x.size for x in leaves])
    return total_sum / jnp.maximum(total_count, 1)


def extract_adam_moments(opt_state: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Extract mu (first moment) and nu (second moment) from an Optax optimizer state."""
    if opt_state is None:
        return None, None
    if hasattr(opt_state, 'mu') and hasattr(opt_state, 'nu'):
        return opt_state.mu, opt_state.nu
    if isinstance(opt_state, (tuple, list)):
        for s in opt_state:
            res_mu, res_nu = extract_adam_moments(s)
            if res_mu is not None and res_nu is not None:
                return res_mu, res_nu
    return None, None


def flatten_pytree(tree: Any) -> jnp.ndarray:
    """Flatten all leaves in a pytree to a single 1D array."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array([])
    return jnp.concatenate([jnp.reshape(x, -1) for x in leaves], axis=0)


def compute_distribution_metrics(
    mu: Optional[Any],
    updates: Any,
    grads: Any,
    nu: Optional[Any],
    lr: float = 3e-4,
    eps: float = 1e-8,
) -> Dict[str, jnp.ndarray]:
    """Compute quantile and extreme-value metrics across all parameters."""
    metrics = {}
    flat_grads = flatten_pytree(grads)
    flat_updates = flatten_pytree(updates)

    if flat_updates.size > 0:
        metrics['update_max'] = jnp.max(jnp.abs(flat_updates))

    if mu is not None:
        flat_mu = flatten_pytree(mu)
        if flat_mu.size > 0:
            abs_mu = jnp.abs(flat_mu)
            metrics['mu_max'] = jnp.max(abs_mu)
            metrics['mu_p95'] = jnp.percentile(abs_mu, 95)
            metrics['mu_p99'] = jnp.percentile(abs_mu, 99)

            if flat_grads.size > 0:
                abs_mu_to_grad = abs_mu / (jnp.abs(flat_grads) + eps)
                metrics['mu_to_grad_p50'] = jnp.percentile(abs_mu_to_grad, 50)
                metrics['mu_to_grad_p95'] = jnp.percentile(abs_mu_to_grad, 95)

    if flat_grads.size > 0 and flat_updates.size > 0:
        abs_update_to_grad = jnp.abs(flat_updates) / (jnp.abs(flat_grads) + eps)
        metrics['update_to_grad_p50'] = jnp.percentile(abs_update_to_grad, 50)
        metrics['update_to_grad_p95'] = jnp.percentile(abs_update_to_grad, 95)

    if nu is not None:
        flat_nu = flatten_pytree(nu)
        if flat_nu.size > 0:
            eff_lr_all = lr / (jnp.sqrt(flat_nu) + eps)
            metrics['effective_lr_max'] = jnp.max(eff_lr_all)
            metrics['effective_lr_p95'] = jnp.percentile(eff_lr_all, 95)

    return metrics


def extract_named_layers(tree: Any, prefix: str = "", max_depth: int = 4) -> Dict[str, Any]:
    """Recursively extract named layer subtrees from a PyTree dictionary."""
    layers = {}
    if isinstance(tree, (dict, flax.core.FrozenDict)):
        for k, v in tree.items():
            if k.startswith('modules_target_'):
                continue
            clean_k = k[len('modules_'):] if k.startswith('modules_') else k
            path = f"{prefix}.{clean_k}" if prefix else clean_k
            if isinstance(v, (dict, flax.core.FrozenDict)):
                has_subdicts = any(isinstance(val, (dict, flax.core.FrozenDict)) for val in v.values())
                if not has_subdicts:
                    layers[path] = v
                else:
                    if max_depth > 0:
                        layers.update(extract_named_layers(v, prefix=path, max_depth=max_depth - 1))
                    else:
                        layers[path] = v
            else:
                layers[path] = v
    return layers


def compute_optimizer_metrics(
    grads: Any,
    updates: Any,
    params: Any,
    opt_state: Any,
    params_t0: Optional[Any] = None,
    params_online_start: Optional[Any] = None,
    lr: float = 3e-4,
    eps: float = 1e-8,
) -> Dict[str, jnp.ndarray]:
    """Compute comprehensive optimizer metrics for a model or module component."""
    grad_norm = tree_l2_norm(grads)
    update_norm = tree_l2_norm(updates)
    param_norm = tree_l2_norm(params)

    # Alignment between steepest descent direction (-grads) and actual updates
    neg_grads = jax.tree_util.tree_map(lambda g: -g, grads)
    cosine_sim_grad_update = tree_cosine_sim(neg_grads, updates, eps=eps)

    metrics = {
        'grad/norm': grad_norm,
        'update/norm': update_norm,
        'param/norm': param_norm,
        'update_to_grad_ratio': update_norm / (grad_norm + eps),
        'update_to_param_ratio': update_norm / (param_norm + eps),
        'cosine_sim_grad_update': cosine_sim_grad_update,
    }

    if params_t0 is not None:
        metrics['param_drift_t0'] = tree_l2_norm(tree_sub(params, params_t0))

    if params_online_start is not None:
        metrics['param_drift_online'] = tree_l2_norm(tree_sub(params, params_online_start))

    mu, nu = extract_adam_moments(opt_state)
    if mu is not None:
        mu_norm = tree_l2_norm(mu)
        metrics['mu_norm'] = mu_norm
        metrics['mu_to_grad_ratio'] = mu_norm / (grad_norm + eps)

    if nu is not None:
        metrics['mean_nu'] = tree_mean(nu)
        metrics['effective_lr'] = tree_effective_lr(nu, lr, eps=eps)

    # Add distribution and quantile metrics
    dist_metrics = compute_distribution_metrics(
        mu=mu,
        updates=updates,
        grads=grads,
        nu=nu,
        lr=lr,
        eps=eps,
    )
    metrics.update(dist_metrics)

    return metrics


def step_shadow_optimizer(
    tx: Any,
    shadow_opt_state: Optional[Any],
    grads: Any,
    params: Any,
    cont_opt_state: Optional[Any] = None,
    cont_updates: Optional[Any] = None,
    eps: float = 1e-8,
) -> Tuple[Optional[Any], Dict[str, jnp.ndarray]]:
    """Step the detached shadow optimizer and compute counterfactual divergence metrics."""
    if shadow_opt_state is None or tx is None:
        return None, {}

    shadow_updates, new_shadow_opt_state = tx.update(grads, shadow_opt_state, params)
    shadow_metrics = {}

    shadow_mu, _ = extract_adam_moments(new_shadow_opt_state)
    cont_mu, _ = extract_adam_moments(cont_opt_state)

    if cont_mu is not None and shadow_mu is not None:
        shadow_metrics['shadow_cosine_sim_mu'] = tree_cosine_sim(cont_mu, shadow_mu, eps=eps)
        shadow_metrics['shadow_mu_norm'] = tree_l2_norm(shadow_mu)

    if cont_updates is not None:
        cont_update_norm = tree_l2_norm(cont_updates)
        shadow_update_norm = tree_l2_norm(shadow_updates)
        shadow_metrics['shadow_update_norm'] = shadow_update_norm
        shadow_metrics['shadow_scale_ratio'] = cont_update_norm / (shadow_update_norm + eps)

    return new_shadow_opt_state, shadow_metrics


def compute_split_gns(
    loss_fn_with_batch: Any,
    params: Any,
    batch: Dict[str, Any],
    eps: float = 1e-8,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Estimate Gradient Noise Scale (GNS) by splitting batch into two halves."""
    batch_size = next(iter(batch.values())).shape[0]
    half_b = batch_size // 2
    batch1 = {k: v[:half_b] for k, v in batch.items()}
    batch2 = {k: v[half_b:2 * half_b] for k, v in batch.items()}

    g1, _ = jax.grad(loss_fn_with_batch, has_aux=True)(params, batch1)
    g2, _ = jax.grad(loss_fn_with_batch, has_aux=True)(params, batch2)

    g_avg = jax.tree_util.tree_map(lambda x, y: 0.5 * (x + y), g1, g2)
    g_diff = jax.tree_util.tree_map(lambda x, y: x - y, g1, g2)

    norm_g_avg_sq = sum([jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(g_avg)])
    var_half = 0.25 * sum([jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(g_diff)])

    gns = (float(half_b) * var_half) / (norm_g_avg_sq + eps)
    return gns, norm_g_avg_sq, var_half


def estimate_hessian_trace(
    loss_fn_with_batch: Any,
    params: Any,
    batch: Dict[str, Any],
    rng: Any,
    num_samples: int = 5,
) -> jnp.ndarray:
    """Hutchinson trace estimator of the Hessian matrix: tr(H) ~= (1/M) sum v_j^T H v_j."""
    def scalar_loss(p):
        loss, _ = loss_fn_with_batch(p, batch)
        return loss

    grad_fn = jax.grad(scalar_loss)

    def hvp(v):
        _, hvp_res = jax.jvp(grad_fn, (params,), (v,))
        return hvp_res

    flat_params, unravel_fn = ravel_pytree(params)
    total_trace = 0.0
    cur_rng = rng

    for _ in range(num_samples):
        cur_rng, subkey = jax.random.split(cur_rng)
        flat_v = jax.random.normal(subkey, flat_params.shape)
        v = unravel_fn(flat_v)
        hv = hvp(v)
        flat_hv, _ = ravel_pytree(hv)
        total_trace = total_trace + jnp.dot(flat_v, flat_hv)

    return total_trace / float(num_samples)
