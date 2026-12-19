import numpy as np

S_low = np.load("./data/fig3_systems/fig3_low.npz")['matrix']
S_med = np.load("./data/fig3_systems/fig3_med.npz")['matrix']
S_high = np.load("./data/fig3_systems/fig3_high.npz")['matrix']

systems = {
    "Low Complexity / High Slack": S_low,
    "Medium Complexity / Medium Slack": S_med,
    "High Complexity / Low Slack": S_high
}

for name, S in systems.items():
    # 1. Marginals and active filtering
    P_m = np.ones(S.shape[0]) / S.shape[0]
    P_w = np.dot(P_m, S)
    active_idx = np.where(P_w > 1e-4)[0]
    
    # 2. Posterior P(M|W)
    S_act = S[:, active_idx]
    P_w_act = P_w[active_idx]
    P_M_W = (S_act * P_m[:, np.newaxis]) / P_w_act[np.newaxis, :]
    P_M_W_norm = P_M_W / P_M_W.sum(axis=0, keepdims=True)
    
    # 3. Stable Vectorized JSD
    P_safe = np.clip(P_M_W_norm, 1e-15, 1.0)
    P_safe /= P_safe.sum(axis=0, keepdims=True)
    
    M = 0.5 * (P_safe[:, :, np.newaxis] + P_safe[:, np.newaxis, :])
    kl_p = np.sum(P_safe[:, :, np.newaxis] * np.log2(P_safe[:, :, np.newaxis] / M), axis=0)
    kl_q = np.sum(P_safe[:, np.newaxis, :] * np.log2(P_safe[:, np.newaxis, :] / M), axis=0)
    jsd_mat = np.clip(0.5 * (kl_p + kl_q), 0.0, 1.0)
    
    triu = jsd_mat[np.triu_indices(len(active_idx), k=1)]
    syn_pairs = np.sum(triu < 0.01)
    tot_pairs = len(triu)
    
    print(f"=== {name} ===")
    print(f"Active Signals: {len(active_idx)}")
    print(f"Mean JSD:       {np.mean(triu):.4f}")
    print(f"Synonym Pairs:  {syn_pairs} / {tot_pairs} ({syn_pairs/tot_pairs*100:.2f}%)\n")
