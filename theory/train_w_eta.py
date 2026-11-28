"""Fine-tune W so the Frobenius gain |eta| is 1.

|eta| = ||W||_F / ||H_eq||_F once phi is aligned (theory/wip_14_10.md §6.2).
The loaded teacher has ||W||_F much smaller than the Rayleigh cascade, so
|eta| ~ 0.12. Scaling W up to the cascade Frobenius norm and dividing the
decoder weight by the same factor leaves the digital map unchanged and
moves |eta| to 1. A short fine-tune then keeps ||W||_F pinned there.

Does not overwrite the original checkpoint.
"""

import os
import sys

import torch
import torch.nn as nn

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "framework"))

from cifar_minimal_dnn import (  # noqa: E402
    _complex_W_from_linear,
    _optimize_phi_frob,
    evaluate,
    load_dataset,
    load_model,
    make_ris_channel_pools,
    save_model,
)

CKPT = os.path.join(
    _REPO, "framework", "models", "mnist_thin_linear_nt16_nr8__epochs500.pt",
)
OUT = os.path.join(
    _REPO, "framework", "models", "mnist_thin_linear_nt16_nr8__epochs500_eta1.pt",
)
N_M = 256
SNR_DB = 40.0
N_PROBE = 8
PHI_ITERS = 80
EPOCHS = 3
BATCH = 256
LR = 1e-4


def _measure_eta(model, H_1, H_2):
    """Mean |eta| and mean ||H_eq||_F from one s-free Frobenius solve."""
    W = _complex_W_from_linear(model)
    phi, eta = _optimize_phi_frob(W, H_1, H_2, H_1.size(-2), iters=PHI_ITERS)
    H_eq = torch.bmm(H_2, torch.bmm(torch.diag_embed(phi), H_1))
    h_f = torch.linalg.matrix_norm(H_eq, ord="fro")
    return float(eta.abs().mean()), float(h_f.mean()), float(torch.linalg.matrix_norm(W, ord="fro"))


def _pin_W(model, target):
    """Project the complex mid onto ||W||_F = target."""
    W = model.mid.W_c
    n = torch.linalg.vector_norm(W).clamp_min(1e-8)
    W.mul_(float(target) / n)


def _absorb_scale(model, alpha):
    """W *= alpha, decoder weight /= alpha. Logits of a linear decoder stay put."""
    with torch.no_grad():
        model.mid.W_c.mul_(alpha)
        model.dec.weight.div_(alpha)


def main():
    device = "cpu"
    torch.manual_seed(0)
    model = load_model(CKPT, device)
    model.snr_db = SNR_DB
    x_tr, y_tr = load_dataset("mnist", train=True)
    x_te, y_te = load_dataset("mnist", train=False)

    H_1, H_2 = make_ris_channel_pools(
        model.n_t, model.n_r, N_M, device, "geometric_rayleigh", None,
        num_channels=N_PROBE, apply_pathloss=True, seed=0,
    )
    acc0 = evaluate(model, x_te, y_te, device)
    eta0, h_f, w_f = _measure_eta(model, H_1, H_2)
    print(f"before | |eta|={eta0:.4f} | ||W||_F={w_f:.3f} | ||H||_F={h_f:.3f} | acc={acc0:.2f}%")

    alpha = h_f / w_f
    _absorb_scale(model, alpha)
    eta1, h_f1, w_f1 = _measure_eta(model, H_1, H_2)
    acc1 = evaluate(model, x_te, y_te, device)
    print(f"absorb | |eta|={eta1:.4f} | ||W||_F={w_f1:.3f} | ||H||_F={h_f1:.3f} | acc={acc1:.2f}% | alpha={alpha:.3f}")

    target = h_f1
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    n = x_tr.size(0)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss, correct, total = 0.0, 0, 0
        for start in range(0, n, BATCH):
            idx = perm[start:start + BATCH]
            logits = model(x_tr[idx])
            loss = loss_fn(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                _pin_W(model, target)
            total_loss += loss.item() * idx.numel()
            correct += (logits.argmax(1) == y_tr[idx]).sum().item()
            total += idx.numel()
        print(
            f"  epoch {epoch + 1}/{EPOCHS} | loss {total_loss / total:.4f} | "
            f"train acc {100.0 * correct / total:.2f}%"
        )

    eta2, h_f2, w_f2 = _measure_eta(model, H_1, H_2)
    acc2 = evaluate(model, x_te, y_te, device)
    print(f"after  | |eta|={eta2:.4f} | ||W||_F={w_f2:.3f} | ||H||_F={h_f2:.3f} | acc={acc2:.2f}%")
    save_model(model, OUT, 500, dataset="mnist")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
