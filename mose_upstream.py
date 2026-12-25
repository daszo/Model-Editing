"""MOSE's weight update (orthogonal rotation) as a drop-in replacement for upstream DOME's stage (c).

MOSE.py holds the same rotation, but on top of the older `common.py` port of DOME (t5-base, one layer per docID
position). This file puts it on the CURRENT pipeline, upstream DOME (`~/projects/GR/DOME`, git 5f6d2bc) as driven by
dome_sequential.py: same edit requests (`build_requests`), same edit vectors z at the last critical FFN output
(`compute_z`), same 5-layer block, same covariance C of the preserved keys, same spreading of the remaining residual
over the layers (layer i of L takes 1/(L - i), re-measured after each layer is written). Only the update itself
differs:

    DOME (additive):  W <- W + R K^T (lam C + K K^T)^-1
    MOSE (rotation):  M = W0 (lam C + K K^T) W0^T + R K^T W0^T,   M = U S V^T,   W <- (U V^T) W0

with K the wo inputs of the requests, R = (z - h) / (L - i) the residual share of this layer and lam =
preserve_lambda * mom2_update_weight. The MOSE expression is MOSE.py `_compute_mose_rotation` with V = W0 K + R
substituted (M = lam W0 C W0^T + V K^T W0^T), so lam has the same meaning as there and as DOME's
mom2_update_weight (C is a mean, K K^T a sum over the requests).

`update_scale` (DOME e8e8481 and later; 1.0 when the hparams have none) multiplies each layer's residual share as in
upstream's apply_dome. `post` adds a step after the rotation P = R W0, for targets a rotation cannot reach:
    'scale'     W = diag(d) P, d per output dimension in closed form, preserving the ORIGINAL outputs:
                min_d |diag(d) P K - V|^2 + lam |diag(d) P - W0|_C^2
    'translate' W = P + D, the additive closed form on what the rotation left, preserving the ROTATED outputs:
                min_D |(P + D) K - V|^2 + lam |D|_C^2  ->  D = (V K^T - P K K^T)(lam C + K K^T)^-1
                (anchored at P on purpose: anchored at W0 the minimiser is DOME's own update, rotation undone)

A rotation keeps |W k| fixed for every key, so a target W0 k + r is only reachable if |W0 k + r| = |W0 k|.
`len_ratio` = |W0 k + r| / |W0 k| per request measures how far the targets are from that (1 = reachable).
"""
from typing import Any, Dict, List, Tuple

import torch

from dome.nethook import encode_batch, get_module


@torch.no_grad()
def _mose_layer_stats(model: Any, tokenizer: Any, requests: List[Dict[str, Any]], zs: torch.Tensor, wo_name: str,
                      out_name: str, scale: float, max_len: int, batch_size: int
                      ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """K K^T and R K^T (as upstream `_layer_stats`), plus how reachable the per-request targets are by a rotation."""
    device: Any = next(model.parameters()).device
    W0: torch.Tensor = get_module(model, wo_name).weight.double()
    KKt: Any = 0
    RKt: Any = 0
    rnorm: float = 0.0
    ratios: List[torch.Tensor] = []
    i: int
    for i in range(0, len(requests), batch_size):
        reqs: List[Dict[str, Any]] = requests[i:i + batch_size]
        enc: Any
        dec: torch.Tensor
        last: torch.Tensor
        enc, dec, last = encode_batch(tokenizer, [r['text'] for r in reqs], [r['prefix'] for r in reqs],
                                      max_len, device, model.config.decoder_start_token_id)
        rows: torch.Tensor = torch.arange(len(reqs), device=device)
        buf: Dict[str, torch.Tensor] = {}
        h1: Any = get_module(model, wo_name).register_forward_hook(
            lambda m, inp, out: buf.__setitem__('k', inp[0][rows, last].double()))
        h2: Any = get_module(model, out_name).register_forward_hook(
            lambda m, inp, out: buf.__setitem__('h', out[rows, last].double()))
        try:
            model(**enc, decoder_input_ids=dec)
        finally:
            h1.remove()
            h2.remove()
        k: torch.Tensor = buf['k']
        r: torch.Tensor = (zs[i:i + batch_size].to(device).double() - buf['h']) * scale
        KKt = KKt + k.T @ k
        RKt = RKt + r.T @ k
        rnorm += r.norm(dim=-1).sum().item()
        wk: torch.Tensor = k @ W0.T
        ratios.append(((wk + r).norm(dim=-1) / wk.norm(dim=-1).clamp_min(1e-12)).float().cpu())
    ratio: torch.Tensor = torch.cat(ratios)
    st: Dict[str, float] = {'resid_mean': rnorm / len(requests), 'len_ratio_mean': ratio.mean().item(),
                            'len_ratio_p50': ratio.median().item(),
                            'frac_len_off_5pct': ((ratio - 1).abs() > 0.05).float().mean().item()}
    return KKt, RKt, st


@torch.no_grad()
def apply_mose(model: Any, tokenizer: Any, requests: List[Dict[str, Any]], zs: torch.Tensor,
               cov: Dict[str, torch.Tensor], hparams: Any, preserve_lambda: float = 1.0, svd_reg: float = 0.0,
               max_len: int = 32, verbose: bool = True, post: str = 'none') -> List[Dict[str, float]]:
    """Edit the model in place, same arguments and layer order as upstream `apply_dome`.
    Returns one stats dict per edited layer."""
    device: Any = next(model.parameters()).device
    out_name: str = hparams.module_tmp.format(hparams.layers[-1])
    lam: float = float(preserve_lambda) * float(hparams.mom2_update_weight)
    u_scale: float = float(getattr(hparams, 'update_scale', 1.0))
    assert post in ('none', 'scale', 'translate'), post
    info: List[Dict[str, float]] = []
    i: int
    layer: int
    for i, layer in enumerate(hparams.layers):
        wo_name: str = hparams.module_tmp.format(layer) + '.wo'
        wo: Any = get_module(model, wo_name)
        KKt: torch.Tensor
        RKt: torch.Tensor
        st: Dict[str, float]
        KKt, RKt, st = _mose_layer_stats(model, tokenizer, requests, zs, wo_name, out_name,
                                         u_scale / (len(hparams.layers) - i), max_len, hparams.key_batch_size)
        W0: torch.Tensor = wo.weight.double()  # (d_model, d_ff)
        A: torch.Tensor = lam * cov[wo_name].to(device).double() + KKt
        M: torch.Tensor = W0 @ A @ W0.T + RKt @ W0.T  # (d_model, d_model)
        if svd_reg > 0:
            M = M + svd_reg * torch.eye(M.size(0), device=device, dtype=M.dtype)
        U: torch.Tensor
        S: torch.Tensor
        Vh: torch.Tensor
        U, S, Vh = torch.linalg.svd(M)
        Rot: torch.Tensor = U @ Vh
        W1: torch.Tensor = Rot @ W0
        C: torch.Tensor = cov[wo_name].to(device).double()
        extra: Dict[str, float] = {}
        if post == 'scale':
            PK: torch.Tensor = W1 @ KKt  # P K K^T
            PC: torch.Tensor = W1 @ C
            num: torch.Tensor = (PK * W0).sum(1) + (W1 * RKt).sum(1) + lam * (PC * W0).sum(1)
            den: torch.Tensor = (PK * W1).sum(1) + lam * (PC * W1).sum(1)
            dvec: torch.Tensor = num / den.clamp_min(1e-12)
            W1 = dvec.unsqueeze(1) * W1
            extra = {'scale_mean': dvec.mean().item(), 'scale_min': dvec.min().item(), 'scale_max': dvec.max().item()}
            del PK, PC
        elif post == 'translate':
            Bm: torch.Tensor = (W0 - W1) @ KKt + RKt  # V K^T - P K K^T, with V = W0 K + R
            Am: torch.Tensor = A.clone()
            Am.diagonal().add_(hparams.ridge)
            Dm: torch.Tensor = torch.linalg.solve(Am, Bm.T).T
            extra = {'translate_norm': Dm.norm().item(), 'rotation_norm': (W1 - W0).norm().item()}
            W1 = W1 + Dm
            del Bm, Am, Dm
        eye: torch.Tensor = torch.eye(Rot.size(0), device=device, dtype=Rot.dtype)
        upd: torch.Tensor = W1 - W0
        wo.weight.copy_(W1.to(wo.weight.dtype))
        st.update({'layer': float(layer), 'lambda': lam, 'rot_minus_I': torch.linalg.matrix_norm(Rot - eye).item(),
                   'update_norm': upd.norm().item(), 'rel_weight_change': (upd.norm() / W0.norm()).item(),
                   'det_sign': torch.sign(torch.linalg.det(Rot)).item(), 'min_singular_M': S[-1].item(), **extra})
        info.append(st)
        if verbose:
            print(f"layer {layer}: |resid| {st['resid_mean']:.3f} |upd| {st['update_norm']:.3f} "
                  f"|R-I| {st['rot_minus_I']:.4f} len_ratio {st['len_ratio_mean']:.3f} "
                  f"(off >5%: {st['frac_len_off_5pct']:.2f})"
                  + ''.join(f" {k} {v:.4g}" for k, v in extra.items()))
    return info
