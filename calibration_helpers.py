import os
import torch



class Keep:
    def __init__(self):
        self.x = None
    def pre(self, module, inp):
        self.x = inp[0].detach().clone()
    def out(self, module, inp, out):
        y = out[0] if isinstance(out, (tuple, list)) else out
        self.x = y.detach().clone()


def try_get_batch(device, batch_size=512, d_model=64):
    #Try to grab a batch from GroupDataset; fallback to random tokens
    try:
        from GroupDataset import GroupDataset
        ds = GroupDataset(batch_size=batch_size, total_batches=1, device=device)
        return next(iter(ds))["inputs"].to(device)
    except Exception:
        return torch.randn(batch_size, 4, d_model, device=device)


def save_calibration(path,
                     pre_pool_mu, pre_pool_std,
                     post_pool_mu, post_pool_std,
                     pre_slots_mu, pre_slots_std,
                     post_slots_mu, post_slots_std,
                     meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "pre":         {"mu": pre_pool_mu,  "std": pre_pool_std},
        "post":        {"mu": post_pool_mu, "std": post_pool_std},
        "pre_slots":   {"mu": pre_slots_mu, "std": pre_slots_std},   # (3,d)
        "post_slots":  {"mu": post_slots_mu,"std": post_slots_std},  # (3,d)
        "meta": meta,
    }, path)








