import os
import torch


# Group multiplication table
D3_MULT = [
    [0,1,2,3,4,5],
    [1,2,0,4,5,3],
    [2,0,1,5,3,4],
    [3,5,4,0,2,1],
    [4,3,5,1,0,2],
    [5,4,3,2,1,0],
]



class Keep:
    def __init__(self):
        self.x = None
    def pre(self, module, inp):
        self.x = inp[0].detach().clone()
    def out(self, module, inp, out):
        y = out[0] if isinstance(out, (tuple, list)) else out
        self.x = y.detach().clone()



def try_get_batch(device, batch_size=512, d_model=64):
    """
	Try to grab a batch from GroupDataset. 
	Use random tokens if it fails.
	"""
    try:
        from GroupDataset import GroupDataset
        ds = GroupDataset(batch_size=batch_size, total_batches=1, device=device)
        return next(iter(ds))["inputs"].to(device)
    except Exception:
        return torch.randn(batch_size, 4, d_model, device=device)




def map_post_to_pre(V_post, cal_stats, per_vertex=False, eps=1e-6):
    """
    V_post: (B,3,d) returns mapped (B,3,d) matching the pre distribution.
    If per_vertex=True, use slot-wise mean/std; else pooled across 3 slots.

	This is to make sure the incoming activation vectors to a circuit have the 
	same stats (mean, std) as what the model was trained on. This is really only
	a worry when doing composition of circuits, since the output of the first circuit
	is used as input to the second circuit, but may have different stats than what
	the second circuit was trained on (which will ruin everything).
    """
    if per_vertex:
        mu_pre_s   = cal_stats["pre_slots"]["mu"].view(1,3,-1).to(V_post.device)
        std_pre_s  = cal_stats["pre_slots"]["std"].view(1,3,-1).to(V_post.device)
        mu_post_s  = cal_stats["post_slots"]["mu"].view(1,3,-1).to(V_post.device)
        std_post_s = cal_stats["post_slots"]["std"].view(1,3,-1).to(V_post.device)
    else:
        mu_pre  = cal_stats["pre"]["mu"].view(1,1,-1).to(V_post.device)
        std_pre = cal_stats["pre"]["std"].view(1,1,-1).to(V_post.device)
        mu_post = cal_stats["post"]["mu"].view(1,1,-1).to(V_post.device)
        std_post= cal_stats["post"]["std"].view(1,1,-1).to(V_post.device)
        mu_pre_s, std_pre_s   = mu_pre.expand(1,3,-1),  std_pre.expand(1,3,-1)
        mu_post_s, std_post_s = mu_post.expand(1,3,-1), std_post.expand(1,3,-1)
    scale = std_pre_s / (std_post_s + eps)
    return (V_post - mu_post_s) * scale + mu_pre_s



# CLR accumulation loop (single-pass vs composed)
def accumulate_clr(model, device, boundary_helpers, cal_stats, per_vertex,
                   batches=100, batch_size=512, d_model=64):
    """
    boundary_helpers: (cap_pre, cap_post, inj_build)
      - cap_pre(X, gid) -> (B,4,d) features at PRE side of boundary for op token
      - cap_post(X, gid) -> (B,4,d) features at POST side of boundary to map vertices
      - inj_build(X_inj) -> returns a handle; while active, replaces PRE inputs with X_inj
    """
    cap_pre, cap_post, inj_build = boundary_helpers
    clr = torch.zeros(6,6, device=device)
    N   = torch.zeros(6,6, device=device)

    for _ in range(batches):
        X  = try_get_batch(device, batch_size=batch_size, d_model=d_model)
        B  = X.shape[0]
        g1 = torch.randint(0, 6, (B,), device=device)
        g2 = torch.randint(0, 6, (B,), device=device)
        gcomp = torch.tensor(
            [D3_MULT[g2_i][g1_i] for g1_i, g2_i in zip(g1.tolist(), g2.tolist())],
            device=device
        )

        with torch.no_grad():
            Y_ref   = model({"inputs": X, "perm_id": gcomp})
            T1_post = cap_post(X, g1)                  # (B,4,d)
            V1_map  = map_post_to_pre(T1_post[:, :3, :], cal_stats, per_vertex=per_vertex)
            T2_pre  = cap_pre(X, g2)                   # (B,4,d)
            X_inj   = torch.cat([V1_map, T2_pre[:, 3:4, :]], dim=1)

        h = inj_build(X_inj)
        Y_comp = model({"inputs": X, "perm_id": g2})
        h.remove()

        # per-sample MSE then aggregate into 6x6
        diff = (Y_comp - Y_ref).pow(2).mean(dim=(1,2))
        for gid2 in range(6):
            for gid1 in range(6):
                m = (g2==gid2) & (g1==gid1)
                if m.any():
                    clr[gid2, gid1] += diff[m].mean()
                    N[gid2, gid1]   += 1

    clr = clr / (N.clamp_min(1.0))
    return clr.detach().cpu().numpy()











