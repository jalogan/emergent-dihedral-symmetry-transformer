import torch
from LinearSAE import LinearSAE
import os
import numpy as np
import matplotlib.pyplot as plt
import cmasher as cmr
from sklearn.decomposition import PCA
import seaborn as sns
import sys
import argparse

plt.rcParams.update({
	"text.usetex": True,
	"font.family":"Helvetica"
})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

op_labels = ['E','R',r'$\mathrm{R}^2$','S','SR',r'S$\mathrm{R}^2$']
op_labels_dict = {i:op for i,op in enumerate(op_labels)}


# =========================
# SAE LOADING / ENCODING
# =========================

def load_sae(sae_path, d_model, k_lat, use_topk=True, k_active=3, device="cuda"):
	data = torch.load(sae_path, map_location=device)
	state_dict = data["state_dict"] if "state_dict" in data else data
	mu = data.get("mu", None)
	sigma = data.get("sigma", None)

	sae = LinearSAE(d_model, k_lat, use_topk=use_topk, k_active=k_active).to(device)
	sae.load_state_dict(state_dict)
	sae.eval()
	return sae, mu, sigma

def encode_with_sae(sae, h, mu=None, sigma=None, device="cuda"):
	# h: (N, d_model) activations from cache
	h = h.to(device)
	if mu is not None and sigma is not None:
		h = (h - mu.to(device)) / sigma.to(device)
	with torch.no_grad():
		recon, codes = sae(h)  # codes already top-k masked if that's how forward() works
	return codes.cpu()  # (N, k_lat)

def compute_operator_selectivity(cache_path, slot_key, sae_path,
								 d_model, k_lat,
								 use_topk=True, k_active=3,
								 device="cuda"):
	"""
	Returns:
	  selectivity: (6, k_lat) avg code per operator (in SAE latent space)
	  sae, mu, sigma: to decode features back to hidden space
	"""
	data = torch.load(cache_path, map_location="cpu")
	H = data[slot_key]      # (N, d_model)
	G = data["perm_id"]     # (N,) operator ids 0..5

	sae, mu, sigma = load_sae(sae_path, d_model, k_lat,
							  use_topk=use_topk,
							  k_active=k_active,
							  device=device)

	codes = encode_with_sae(sae, H, mu, sigma, device=device)  # (N, k_lat)

	# Average code per operator
	k_lat = codes.shape[1]
	selectivity = torch.zeros(6, k_lat)
	for g in range(6):
		mask = (G == g)
		if mask.any():
			selectivity[g] = codes[mask].mean(dim=0)

	return selectivity, sae, mu, sigma




# =========================
# PLOTTING: SAE feature heatmap, overlaps
# =========================

def plot_operator_heatmap(data: np.ndarray, title: str, out_png: str):
	assert data.ndim == 2 and data.shape[0]==6, f"Must be (operators, k_lat), got {data.shape}"

	fig, ax = plt.subplots(figsize=(8,4))
	im = ax.imshow(data, aspect='auto', interpolation='nearest')
	fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	ax.set_yticks(range(6))
	ax.set_yticklabels(op_labels)

	k_lat = data.shape[1]
	tick_pos = np.linspace(0, k_lat-1, num=9, dtype=int)
	ax.set_xticks(tick_pos)
	ax.set_xticklabels([str(t) for t in tick_pos], rotation=45, ha='right')

	ax.set_xlabel('Feature Index (SAE space)', fontsize=14)
	ax.set_ylabel(r'Operator $g$', fontsize=14)
	ax.set_title(f"{title}")

	ax.tick_params(labelsize=12)

	# divider lines to see columns
	group = 8
	color = (10/255, 10/255, 10/255, 1)
	for x in range(0, data.shape[1], group):
		ax.axvline(x - 0.5, color=color, linewidth=0.3)

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.tight_layout()
	fig.savefig(out_png, dpi=300)
	plt.close(fig)





def plot_multi_operator_heatmaps(datasets, out_png, title, sharex=True, cmap='viridis', vmin=None, vmax=None, SAE=True):
	assert datasets['vert0'].ndim == 2 and datasets['vert0'].shape[0]==6, f"Must be (operators, k_lat), got {datasets['vert0'].shape}"

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Operator Token"
	}

	n = len(datasets)
	figsize = (12, 3*n)
	fig, axes = plt.subplots(n, 1, sharex=sharex, figsize=figsize, constrained_layout=True)

	if n == 1:
		axes = [axes]

	# compute global colorbar limits
	if vmin==None and vmax==None:
		all_z = np.concatenate([datasets[slot].ravel() for slot in datasets])
		vmin, vmax = all_z.min(), all_z.max()

	im_list = []
	for ax, slot in zip(axes, datasets):
		im = ax.imshow(datasets[slot], aspect='auto', interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
		im_list.append(im)
		ax.set_ylabel(r'Operator $g$', fontsize=26)
		ax.set_title(title.format(names[slot]), fontsize=24)
		ax.set_yticks(range(6))
		ax.set_yticklabels(op_labels, fontsize=24)

		# divider lines to see columns
		group = 8
		color = (10/255, 10/255, 10/255, 1)
		for x in range(0, datasets[slot].shape[1], group):
			ax.axvline(x - 0.5, color=color, linewidth=0.3)

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	k_lat = datasets[slot].shape[1]
	tick_pos = np.linspace(0, k_lat-1, num=9, dtype=int)
	ax.set_xticks(tick_pos)
	ax.set_xticklabels([str(t) for t in tick_pos], rotation=45, ha='right')

	if SAE:
		ax.set_xlabel('Feature Index (SAE space)', fontsize=26)
		cbar = fig.colorbar(im_list[0], ax=axes, fraction=0.046, pad=0.04)
		cbar.ax.tick_params(labelsize=22) 
	else:
		ax.set_xlabel('Feature Index (hidden space, post-encoder)', fontsize=26)
		ticks = np.arange(vmin, vmax+1.0, 1.0)
		cbar = fig.colorbar(im_list[0], ax=axes, fraction=0.046, pad=0.04)
		cbar.set_ticks(ticks)
		cbar.ax.tick_params(labelsize=24) 

	ax.tick_params(labelsize=24)

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png, dpi=300)
	plt.close(fig)





def op_overlap_matrix(selectivity):
	"""
	Given selectivity (6, k_lat):
	returns 6x6 similarity matrix between operators.
	"""
	sel = selectivity.clone()
	eps = 1e-8

	norms = sel.norm(dim=1, keepdim=True).clamp_min(eps)
	normed = sel / norms
	sim = normed @ normed.t()  # (6,6)
	return sim




def plot_op_overlap_heatmap(mat, title, out_png):

	fig, ax = plt.subplots(figsize=(4,4))
	im = ax.imshow(mat.numpy(), vmin=0, vmax=1 if mat.max()<=1 else None)

	fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	ax.set_xticks(range(6))
	ax.set_xticklabels(op_labels)
	ax.set_yticks(range(6))
	ax.set_yticklabels(op_labels)
	ax.set_xlabel(r'$g_1$', fontsize=14)
	ax.set_ylabel(r'$g_2$', fontsize=14)
	ax.set_title(title, fontsize=14)
	ax.tick_params(labelsize=12)

	fig.tight_layout()
	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png, dpi=300)
	plt.close(fig)


def plot_multi_op_overlap_heatmaps(mats, title, out_png, sharey=True):

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Op Token"
	}

	n = len(mats)

	figsize = (2*n, 2*n)
	fig, axes = plt.subplots(n//2, n//2, sharey=sharey, sharex=True, figsize=figsize, constrained_layout=True)
	axes = list(axes.ravel())

	if n == 1:
		axes = [axes]

	im_list = []
	for idx, (ax, slot) in enumerate(zip(axes, mats)):
		im = ax.imshow(mats[slot].numpy(), vmin=0, vmax=1 if mats[slot].max()<=1 else None)
		if idx>1:
			ax.set_xlabel(r'$g_1$', fontsize=22)
			ax.set_xticks(range(6))
			ax.set_xticklabels(op_labels)
		ax.set_title(title.format(names[slot]), fontsize=16)


	cbar = fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
	cbar.ax.tick_params(labelsize=20) 

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	axes[0].set_yticks(range(6))
	axes[0].set_yticklabels(op_labels)
	axes[0].set_ylabel(r'$g_2$', fontsize=22)

	axes[2].set_ylabel(r'$g_2$', fontsize=22)


	for ax in axes:
		ax.tick_params(labelsize=20)

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png, dpi=300)
	plt.close(fig)




# =========================
# CIRCUIT DECODE BACK TO HIDDEN SPACE
# =========================
'''
def topk_features_for_operator(selectivity, operator_idx, K=5):
	row = selectivity[operator_idx]  # (k_lat,)
	vals, idx = torch.topk(row, K)
	# return feature indices and strength
	return idx, vals


def get_decoder_directions(sae, feat_idx_list):
	"""
	sae.dec.weight shape is (d_model, k_lat).
	Column i is the hidden-space direction for latent feature i.
	L2-normalize for comparability.
	"""
	W = sae.dec.weight.detach().cpu()  # (d_model, k_lat)
	dirs = []
	for f in feat_idx_list:
		v = W[:, f]  # (d_model,)
		dirs.append(v / (v.norm() + 1e-8))
	dirs = torch.stack(dirs, dim=0)  # (K, d_model)
	return dirs


def summarize_operator_circuits(selectivity, sae, operator_idx, op_name, K=5, out_path="./models/SAE/"):
	"""	
	Retrieve the top K feature vectors from the decoder cols as unit vectors for this operator-vertex pair.
	This gives the top K activation vectors of the features in hidden space that make up this operator-vertex pair.
	"""

	# dirs are normalized decoder vectors in hidden space
	idx, vals = topk_features_for_operator(selectivity, operator_idx, K=K)
	dirs = get_decoder_directions(sae, idx.tolist())  # (K, d_model)

	os.makedirs(out_path, exist_ok=True)

	torch.save({
		"feature_idx": idx,
		"avg_activation": vals,
		"hidden_dirs": dirs,  
	}, os.path.join(out_path, f"{op_name}_circuits.pt"))

	print(f"Top {K} features for operator {op_name}:")
	for k in range(K):
		print(f"  feature {idx[k].item()}, mean act {vals[k].item():.3f}")

	return idx, vals, dirs
'''



# =========================
# HIDDEN-SPACE HEATMAPS AND OVERLAP
# =========================

def hidden_operator_means(cache_path, slot_key):
	"""
	For a given slot (vert0, vert1, vert2, op)
	return (6, d_model) mean hidden activation per operator.
	"""
	data = torch.load(cache_path, map_location="cpu")
	# post-encoder activations for that vertex
	H = data[slot_key]      # (N, d_model) 
	G = data["perm_id"]     # (N,)
	d_model = H.shape[1]
	means = torch.zeros(6, d_model)
	for g in range(6):
		m = (G == g)
		if m.any():
			means[g] = H[m].mean(dim=0)
	return means  # (6, d_model)

'''
def plot_hidden_heatmap(hidden_means, title, out_png):
	fig, ax = plt.subplots(figsize=(8,3))
	im = ax.imshow(hidden_means.numpy(),
				   aspect='auto',
				   interpolation='nearest',
				   cmap=cmr.wildfire,
				   vmin=-5.0, vmax=5.0)
	fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

	ax.set_yticks(range(6))
	ax.set_yticklabels(op_labels)

	d_model = hidden_means.shape[1]
	tick_positions = np.linspace(0, d_model-1, num=min(d_model,9), dtype=int)
	ax.set_xticks(tick_positions)
	ax.set_xticklabels([str(t) for t in tick_positions], rotation=45, ha='right')
	ax.set_xlabel("Hidden Space (post-encoder)", fontsize=14)
	ax.set_ylabel(r"Operator $g$", fontsize=14)
	ax.set_title(title)

	fig.tight_layout()
	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png, dpi=200)
	plt.close(fig)
	print(f"wrote {out_png}")
'''

def op_overlap_hidden(hidden_means):
	"""
	cosine similarity between operator mean hidden vectors at this slot.
	Returns (6,6).
	"""
	x = hidden_means.clone()
	x = torch.nn.functional.normalize(x, dim=1)
	return x @ x.T

'''
def plot_multi_hidden_heatmaps(hidden_means, title, out_png, sharey=True):

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Operator Token"
	}

	n = len(hidden_means)
	figsize = (4*n, 4)
	fig, axes = plt.subplots(1, n, sharey=sharey, figsize=figsize, constrained_layout=True)

	if n == 1:
		axes = [axes]

	im_list = []
	for ax, slot in zip(axes, hidden_means):
		im = ax.imshow(hidden_means[slot].numpy(), aspect='auto', interpolation='nearest', cmap=cmr.wildfire, vmin=-5.0, vmax=5.0)
		d_model = hidden_means[slot].shape[1]
		tick_positions = np.linspace(0, d_model-1, num=min(d_model,9), dtype=int)
		ax.set_xticks(tick_positions)
		ax.set_xticklabels([str(t) for t in tick_positions], rotation=45, ha='right')
		ax.set_xlabel("Hidden Space (post-encoder)", fontsize=14)
		ax.set_title(title.format(names[slot]), fontsize=14)

	cbar = fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
	cbar.ax.tick_params(labelsize=14)

	ax.set_yticks(range(6))
	ax.set_yticklabels(op_labels)
	ax.set_ylabel(r"Operator $g$", fontsize=14)

	for ax in axes:
		ax.tick_params(labelsize=14)

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png, dpi=200)
	plt.close(fig)
'''








# =========================
# GLOBAL 18x18 SIMILARITY HEATMAP
# =========================

def build_global_op_vectors(hidden_means_dict):
	"""
	hidden_means_dict:
	  {
		"vert0": (6, d_model),
		"vert1": (6, d_model),
		"vert2": (6, d_model),
	  }

	Returns:
	  matrix: (18, d_model)
	  labels: list of strings length 18 like "v0:E", "v0:R", ...
	"""
	rows = []
	labels = []
	for vert_name in ["vert0","vert1","vert2"]:
		H = hidden_means_dict[vert_name]  # (6, d_model)
		for g_idx, g_name in enumerate(op_labels):
			rows.append(H[g_idx].unsqueeze(0))  # (1, d_model)
			labels.append(f"{vert_name}:{g_name}")
	big_mat = torch.cat(rows, dim=0)  # (18, d_model)
	return big_mat, labels





def global_overlap_heatmap(big_mat, out_png):
	"""
	big_mat: (18, d_model)
	plot 18x18 inner product between all normalized pairs
	"""

	fsize = 16
	tsize = 18

	# normalize rows
	X = torch.nn.functional.normalize(big_mat, dim=1)
	M = X @ X.T  # (18, 18)

	verts = ["Vertex 0", "Vertex 1", "Vertex 2"]
	ops_per_vert = len(op_labels)
	n_verts = len(verts)

	# Build tick labels
	#labels = [f"{v}:{o}" for v in range(n_verts) for o in op_labels]
	labels = op_labels * n_verts

	fig, ax = plt.subplots(figsize=(8, 8))

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	# heatmap
	sns.heatmap(
		M.numpy(),
		ax=ax,
		cmap="RdBu_r",
		vmin=-1, 
		vmax=1,
		center=0,
		xticklabels=labels,
		yticklabels=labels,
		square=True,
		#cbar_kws={"label": "Overlap"}
	)

	cbar = ax.collections[0].colorbar
	cbar.ax.tick_params(labelsize=fsize)
	cbar.set_label("Overlap", fontsize=fsize)
	cbar.ax.yaxis.labelpad = 15

	# Make ticks cleaner
	ax.tick_params(axis='x', rotation=0, labelsize=fsize-2)
	ax.tick_params(axis='y', rotation=0, labelsize=fsize-2)

	# Draw dividers between vertex groups
	for k in range(1, n_verts+1):
		ax.axhline(k * ops_per_vert, color='black', lw=1, xmin=-0.01, xmax=1.01, clip_on=False)
		ax.axvline(k * ops_per_vert, color='black', lw=1, ymin=-0.01, ymax=1.01, clip_on=False)

	# Add grouped labels (Vertex 0,1,2)
	group_centers = [ops_per_vert/2 + i*ops_per_vert for i in range(n_verts)]

	for i, label in enumerate(verts):
		# super axis labels x-axis
		ax.text(group_centers[i], M.shape[0]+1.2, label,
				ha='center', va='top', fontsize=fsize, fontweight='bold', rotation=0)
		# super axis labels y-axis
		ax.text(-1.2, group_centers[i], label,
				ha='right', va='center', fontsize=fsize, fontweight='bold', rotation=90)

	ax.set_title("Cross-vertex operator similarity\n(hidden space)", fontsize=tsize, pad=20)

	plt.tight_layout()

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	plt.savefig(out_png, dpi=300)
	plt.close()








# =========================
# PCA of hidden activation mean directions
# =========================

def pca_hidden_means_scatter(hidden_means_all, all_meta, out_png):

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Operator Token"
	}


	# hidden_means_all: tensor (18, d_model)
	X = hidden_means_all.detach().cpu().numpy()  # (18, 64) for example

	pca = PCA(n_components=2)
	X2 = pca.fit_transform(X)  # (18, 2)

	op_colors = {op:color for op,color in zip(op_labels, plt.cm.tab10.colors[:len(op_labels)])}

	verts = sorted(set(v for (v,op) in all_meta))
	ops   = sorted(set(op for (v,op) in all_meta))

	markers = {v:m for v,m in zip(verts, ["o","s","^","D","P","X"])}
	#colors  = {op:c for op,c in zip(ops, plt.cm.tab10.colors[:len(ops)])}

	plt.figure(figsize=(5,4))
	for (vname, oname), pt in zip(all_meta, X2):
		plt.scatter(pt[0], pt[1],
					marker=markers[vname],
					color=op_colors[oname],
					edgecolor='k',
					linewidth=0.4,
					s=60,
					alpha=0.8)


	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')


	plt.xlabel("PCA dim 1", fontsize=10)
	plt.ylabel("PCA dim 2", fontsize=10)

	plt.title("PCA of averaged hidden operator activations", fontsize=12)

	plt.tick_params(labelsize=10)

	plt.xticks(np.arange(-8, 6+2, 2))
	plt.yticks(np.arange(-8, 4+2, 2))


	# build legends
	from matplotlib.lines import Line2D

	verts_legend = [Line2D([0],[0], marker=markers[v], color='w',
						   markerfacecolor='gray', markeredgecolor='k', markersize=8, markeredgewidth=0.5,
						   label=names[v], linestyle='') for v in verts]
	ops_legend = [Line2D([0],[0], marker='o', color='w',
						 markerfacecolor=op_colors[o], markeredgecolor='k', markersize=8, markeredgewidth=0.5,
						 label=o, linestyle='') for o in op_colors]

	# Add first legend
	leg1 = plt.legend(handles=verts_legend, title="Vertex",
					  bbox_to_anchor=(0.84, 0.01), loc='lower right', borderaxespad=0., fontsize=10, title_fontsize=12)
	plt.gca().add_artist(leg1)

	# Add second legend
	plt.legend(handles=ops_legend, title="Operator",
			   bbox_to_anchor=(0.99, 0.01), loc='lower right', borderaxespad=0., fontsize=10, title_fontsize=12)

	plt.gca().add_artist(leg1)

	plt.tight_layout(rect=[0, 0, 1.25, 1])

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	plt.savefig(out_png, bbox_inches='tight', dpi=300)
	plt.close()




# =========================
# PCA of hidden activation direction samples (not averaged)
# =========================

def pca_hidden_samples_scatter(cache_path, slot_key, out_png, max_points=3000):

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Operator Token"
	}

	data = torch.load(cache_path, map_location='cpu')
	H = data[slot_key]
	G = data["perm_id"]

	N = H.shape[0]
	if N > max_points:
		idx = torch.randperm(N)[:max_points]
		H = H[idx]
		G = G[idx]

	op_colors = plt.cm.tab10.colors[:len(op_labels)]

	X = H.numpy()

	pca = PCA(n_components=2)
	X2 = pca.fit_transform(X)


	plt.figure(figsize=(7,6))
	for g in range(len(op_labels)):
		mask = (G==g)
		plt.scatter(X2[mask,0], X2[mask,1], s=8, c=[op_colors[g]], alpha=0.4, label=op_labels[g])


	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	plt.xlabel("PCA dim 1", fontsize=14)
	plt.ylabel("PCA dim 2", fontsize=14)

	plt.title(f"PCA of individual hidden activations ({names[slot_key]})", fontsize=16)

	plt.tick_params(labelsize=14)

	from matplotlib.lines import Line2D
	ops_legend = [Line2D([0],[0], marker='o', color='w',
						 markerfacecolor=op_colors[o], markeredgecolor='k',
						 label=op_labels_dict[o], linestyle='') for o in op_labels_dict]

	# Add the legend
	leg = plt.legend(handles=ops_legend, title="Operator", loc='upper left', bbox_to_anchor=(1.01,1.0), fontsize=14, title_fontsize=16)

	plt.tight_layout()

	plt.savefig(out_png, bbox_inches='tight', dpi=300)
	plt.close()




def multi_pca_hidden_samples_scatter(cache_path, verts, out_png, max_points=3000):

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Operator Token"
	}

	op_colors = plt.cm.tab10.colors[:len(op_labels)]

	fsize = 22
	title_size = 24

	X2 = {}
	G = {}
	for slot in verts:

		data = torch.load(cache_path, map_location='cpu')
		H = data[slot]
		G_ = data["perm_id"]

		N = H.shape[0]
		if N > max_points:
			idx = torch.randperm(N)[:max_points]
			H = H[idx]
			G_ = G_[idx]

		G[slot] = G_

		X = H.numpy()

		pca = PCA(n_components=2)
		X2[slot] = pca.fit_transform(X)


	fig, ax = plt.subplots(figsize=(20,6), ncols=3)

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')


	for ax_, slot in zip(np.arange(len(ax)), verts):
		for g in range(len(op_labels)):
			mask = (G[slot]==g)
			ax[ax_].scatter(X2[slot][mask,0], X2[slot][mask,1], s=8, c=[op_colors[g]], alpha=0.4, label=op_labels[g])
			ax[ax_].set_title(f"{names[slot]}", fontsize=title_size)

			ax[ax_].set_xlabel("PCA dim 1", fontsize=fsize)
			ax[ax_].tick_params(labelsize=14)

	ax[0].set_ylabel("PCA dim 2", fontsize=fsize)


	from matplotlib.lines import Line2D
	ops_legend = [Line2D([0],[0], marker='o', color='w',
						 markerfacecolor=op_colors[o], markeredgecolor='k', markersize=16.0,
						 label=op_labels_dict[o], linestyle='') for o in op_labels_dict]


	# Add the legend
	leg = ax[-1].legend(handles=ops_legend, title="Operator", loc='upper left', bbox_to_anchor=(1.01,1.0), fontsize=fsize, title_fontsize=title_size)

	fig.suptitle("PCA of individual hidden activations", fontsize=title_size)

	plt.tight_layout()

	plt.savefig(out_png, bbox_inches='tight', dpi=300)
	plt.close()









# =========================
# MAIN
# =========================

if __name__=="__main__":


	ap = argparse.ArgumentParser()
	ap.add_argument('--cache', type=str, default="./models/SAE/post_encoder_cache_for_sae.pt")
	ap.add_argument('--out', type=str, default="./analysis/")
	args = ap.parse_args()

	outpath = args.out
	cache = args.cache


	inpaths = {
		"vert0":"./models/SAE/post_encoder_sae_vert0.pt",
		"vert1":"./models/SAE/post_encoder_sae_vert1.pt",
		"vert2":"./models/SAE/post_encoder_sae_vert2.pt",
		"op":"./models/SAE/post_encoder_sae_op.pt"
	}

	names = {
		"vert0":"Vertex 0",
		"vert1":"Vertex 1",
		"vert2":"Vertex 2",
		"op":"Operator Token"
	}

	ops = {i:op for i,op in zip(range(6), op_labels)}
	#print(ops)

	hidden_means_all = {}   # for vert0,1,2 we’ll store (6,d_model)
	alias_scores = {}       # per vertex
	all_hidden_dirs = []    # for PCA scatter
	all_meta = []           # (vertex, opname) tags for each dir we add



	# Prepare data for plotting
	select = {}
	M_saes = {}
	means_verts = {}
	M_hidden_verts = {}
	for slot in ["vert0", "vert1", "vert2", "op"]:

		# --- SAE selectivity for this slot ---
		# Plot all operator selectivity heatmaps in one figure
		selectivity, sae, mu, sigma = compute_operator_selectivity(
			cache_path=cache, slot_key=slot, sae_path=inpaths[slot],
			d_model=64, k_lat=256, use_topk=True, k_active=3, device=device
		)
		select[slot] = selectivity.numpy()

		# Prepare overlap matrices
		M_saes[slot] = op_overlap_matrix(selectivity)

		# Prepare hidden space means and overlap matrices
		means_verts[slot] = hidden_operator_means(cache, slot)
		M_hidden_verts[slot] = op_overlap_hidden(means_verts[slot])

		if slot in ["vert0","vert1","vert2"]:
			hidden_means_all[slot] = means_verts[slot]
			alias_scores[slot] = op_overlap_hidden(means_verts[slot])


	# flatten verts to (18,d_model) tensor and build labels
	big_mat_hidden_means, labels = build_global_op_vectors(hidden_means_all)

	all_meta = []
	for lab in labels:
		vert, op = lab.split(":")
		all_meta.append((vert, op))




	## PLOTS ##

	# --- SAE-space ---
	plot_multi_operator_heatmaps(
		datasets=select,
		title="{} Feature Space",
		out_png=os.path.join(outpath, f"all_verts_SAE_feature_heatmap.png")
	)

	plot_multi_op_overlap_heatmaps(
		mats=M_saes,
		title="Operator overlap at {}\n(similarity in SAE space)",
		out_png=os.path.join(outpath, "all_SAE_operator_overlap_heatmaps.png")
	)



	# --- Hidden-space ---
	plot_multi_operator_heatmaps(
		datasets=means_verts,
		title="{} Hidden Space",
		out_png=os.path.join(outpath, f"all_hidden_space_heatmaps.png"),
		cmap=cmr.wildfire,
		vmin=-5.0,
		vmax=5.0,
		SAE=False
	)

	plot_multi_op_overlap_heatmaps(
		mats=M_hidden_verts,
		title="Operator overlap at {}\n(similarity in hidden space)",
		out_png=os.path.join(outpath, "all_hidden_operator_overlap_heatmaps.png")
	)


	# --- PCA of hidden space ---
	pca_hidden_means_scatter(
		big_mat_hidden_means, all_meta,
		out_png=os.path.join(outpath, "PCA_hidden_means_scatter.png")
	)
	
	slots = ['vert0', 'vert1', 'vert2']

	for slot in slots:
		pca_hidden_samples_scatter(
			cache, slot, 
			out_png=os.path.join(outpath, f"PCA_hidden_samples_scatter_{slot}.png")
		)
	
	multi_pca_hidden_samples_scatter(
		cache, slots, 
		out_png=os.path.join(outpath, f"PCA_hidden_samples_scatter_all_verts.png")
	)


	# --- Cross-vertex heatmap 18x18 ---
	global_overlap_heatmap(
		big_mat_hidden_means,
		out_png=os.path.join(outpath, "global_cross_vertex_overlap_hidden.png")
	)












