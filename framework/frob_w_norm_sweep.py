"""Which ||W||_F the Frobenius phi solver can imitate.

Same wireless settings as:

    python framework/cifar_minimal_dnn.py --load true \\
      --data cifar --teacher thin --inter linear \\
      --n_t 16 --n_r 8 --epochs 500 \\
      --phi_frob --phi_iters 120 \\
      --channel_type geometric_rayleigh \\
      --n_m 2048

One random complex direction is scaled to each target ||W||_F^2 and matched on
the same batch of channels. The batch is 256, the Batch printed by that
command (it does not pass --batch_size). eta = sqrt(N_t N_r N_m).
Prints mean cosine(vec(W), vec(H/eta)) and E||H/eta||_F^2 / ||W||_F^2.
"""

import math

import torch
import torch.nn.functional as F

from cifar_minimal_dnn import _frob_eta, _optimize_phi_frob, make_ris_channel_pools

N_T = 16
N_R = 8
N_M = 2048
PHI_ITERS = 120
BATCH = 256  # Batch printed by the CLI above (DEFAULT_BATCH_SIZE)
CHANNEL_TYPE = "geometric_rayleigh"
SEED = 0
# Trained CIFAR thin W sits at 13.65567. Log grid around it, small to large.
W_FROB2 = (
    0.1, 0.3, 1.0, 3.0, 10.0, 13.65567, 30.0, 60.0, 100.0, 300.0, 1000.0,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eta = _frob_eta(N_M, N_T, N_R, None)
    torch.manual_seed(SEED)
    H_1, H_2 = make_ris_channel_pools(
        N_T, N_R, N_M, device, CHANNEL_TYPE, kappa=None,
        num_channels=BATCH, apply_pathloss=True, seed=SEED,
    )
    H_2_scaled = H_2 / eta

    direction = torch.randn(N_R, N_T, dtype=torch.complex64, device=device)
    direction = direction / direction.norm()

    print(
        f"device={device} | Nt={N_T} Nr={N_R} Nm={N_M} | batch={BATCH} | "
        f"phi_iters={PHI_ITERS} | eta={eta:.6g} | {CHANNEL_TYPE} | pathloss=on"
    )
    print(
        f"{'||W||_F^2':>12} | {'E||H/eta||_F^2':>16} | {'ratio':>8} | "
        f"{'mean cos':>8} | {'rel ||W-H||':>12}"
    )
    for target in W_FROB2:
        W = direction * math.sqrt(float(target))
        phi, _ = _optimize_phi_frob(
            W, H_1, H_2_scaled, N_M, sigma_half=None, iters=PHI_ITERS,
        )
        H_eq = torch.bmm(H_2_scaled, H_1 * phi.unsqueeze(-1))
        h_f2 = H_eq.abs().pow(2).sum(dim=(-2, -1))
        w_flat = torch.view_as_real(W).reshape(1, -1).expand(BATCH, -1)
        h_flat = torch.view_as_real(H_eq).reshape(BATCH, -1)
        cos = F.cosine_similarity(w_flat, h_flat, dim=1)
        resid = torch.linalg.norm(W.unsqueeze(0) - H_eq, dim=(-2, -1))
        rel = resid.mean() / math.sqrt(float(target))
        mean_h = float(h_f2.mean())
        ratio = mean_h / float(target)
        print(
            f"{float(target):12.5g} | {mean_h:16.6e} | {ratio:8.4f} | "
            f"{float(cos.mean()):8.4f} | {float(rel):12.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
