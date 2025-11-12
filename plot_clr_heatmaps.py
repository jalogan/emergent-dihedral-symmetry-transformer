import os, json, argparse
import numpy as np
import matplotlib.pyplot as plt
import sys

plt.rcParams.update({
	"figure.dpi": 140,
	"savefig.bbox": "tight",
	"text.usetex": True,
	"font.family":"serif"
})


'''
	Usage examples:
	# Plot three matrices
	python3 plot_clr_heatmaps.py \
		--data ./closure/pre_post_encoder_CLR.npy "Encoder boundary" \
		--data ./closure/pre_post_ln1_attn_CLR.npy "LN1 + Attention boundary" \
		--data ./closure/pre_post_attnONLY_CLR.npy "Attention-only boundary" \
		--out_dir ./closure \
		--vmin 0 \
		--vmax 1.6	

	python3 plot_clr_heatmaps.py \
		--data ./closure/pre_post_encoder_CLR.npy "Encoder boundary" \
		--data ./closure/pre_post_ln1_attn_CLR.npy "LN1 + Attention boundary" \
		--data ./closure/pre_post_attnONLY_CLR.npy "Attention-only boundary" \
		--data ./closure/pre_post_encoder_CLR_cont_closure.npy "Encoder boundary" \
		--data ./closure/pre_post_ln1_attn_CLR_cont_closure.npy "LN1 + Attention boundary" \
		--data ./closure/pre_post_attnONLY_CLR_cont_closure.npy "Attention-only boundary" \
		--out_dir ./closure

	python3 plot_clr_heatmaps.py \
		--data ./closure/pre_post_encoder_CLR_cont_closure_lat.npy "Encoder boundary" \
		--data ./closure/pre_post_ln1_attn_CLR_cont_closure_lat.npy "LN1 + Attention boundary" \
		--data ./closure/pre_post_attnONLY_CLR_cont_closure_lat.npy "Attention-only boundary" \
		--out_dir ./closure

	 Saves: CLR png per npy data.
'''




def plot_heatmap(clr: np.ndarray, title: str, out_png: str, vmin: float=None, vmax: float=None):
	assert clr.shape == (6,6), f"CLR must be 6×6, got {clr.shape}"
	fig, ax = plt.subplots(figsize=(4.8,4.2))

	if vmin==None and vmax==None:
		im = ax.imshow(clr, aspect='equal')
		cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='MSE')#label='CLR (MSE)')
	else:
		im = ax.imshow(clr, aspect='equal', vmin=vmin, vmax=vmax)
		cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='MSE')#label='CLR (MSE)')

	plt.rc('text', usetex=True)
	plt.rc('font', family='serif')

	ax.set_xticks(range(6), ['E','R','$R^2$','S','SR',r'S$\mathrm{R}^2$'])
	ax.set_yticks(range(6), ['E','R','$R^2$','S','SR',r'S$\mathrm{R}^2$'])
	ax.set_xlabel(r'$g_1$', fontsize=16)
	ax.set_ylabel(r'$g_2$', fontsize=16)
	ax.tick_params(labelsize=14)
	ax.set_title(f"{title}\nmean={clr.mean():.4f}", fontsize=16)
	for i in range(6):
		for j in range(6):
			ax.text(j, i, f"{clr[i,j]:.2f}", ha='center', va='center', fontsize=10)

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png)
	plt.close(fig)




def plot_multi_heatmaps(clrs, out_png, vmin, vmax, sharey=True):

	n = len(clrs)
	figsize = (5*n, 5)
	fig, axes = plt.subplots(1, n, sharey=sharey, figsize=figsize, constrained_layout=True)

	# Make sure axes is iterable
	if n == 1:
		axes = [axes]

	im_list = []
	for ax, name in zip(axes, clrs):

		if vmin==None and vmax==None:
			im = ax.imshow(clrs[name], aspect='equal')
		else:
			im = ax.imshow(clrs[name], aspect='equal', vmin=vmin, vmax=vmax)
		im_list.append(im)

		plt.rc('text', usetex=True)
		plt.rc('font', family='serif')

		ax.set_xticks(range(6), ['E','R','$R^2$','S','SR',r'S$\mathrm{R}^2$'])
		ax.set_xlabel(r'$g_1$', fontsize=18)
		ax.set_title(f"{name}\nmean={clrs[name].mean():.4f}", fontsize=16)
		for i in range(6):
			for j in range(6):
				ax.text(j, i, f"{clrs[name][i,j]:.2f}", ha='center', va='center', fontsize=16)

	for ax in axes:
		ax.tick_params(labelsize=14)

	axes[0].set_yticks(range(6), ['E','R','$R^2$','S','SR',r'S$\mathrm{R}^2$'])
	axes[0].set_ylabel(r'$g_2$', fontsize=18)

	cbar = fig.colorbar(im_list[0], ax=axes, fraction=0.046, pad=0.04, label='MSE')
	cbar.ax.tick_params(labelsize=18) 

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	fig.savefig(out_png)
	plt.close(fig)








if __name__ == "__main__":

	ap = argparse.ArgumentParser()
	ap.add_argument("--data", nargs=2, action="append", metavar=("NPY_PATH","TITLE"),
					help="path to CLR .npy and a title for that data's plot.")
	ap.add_argument("--out_dir", type=str, required=True)
	ap.add_argument("--vmin", type=float, default=None)
	ap.add_argument("--vmax", type=float, default=None)
	args = ap.parse_args()

	if not args.data:
		raise SystemExit("Provide at least one --data <npy> <title> pair.")

	os.makedirs(args.out_dir, exist_ok=True)

	# Plot all heatmaps in subplots
	clrs = {}
	for npy_path, title in args.data:
		clrs[title] = np.load(npy_path)
	plot_multi_heatmaps(clrs, args.out_dir+"/all_CLR_heatmaps.png", vmin=args.vmin, vmax=args.vmax)

	# Plot single heatmaps
	'''
	for npy_path, title in args.data:
		clr = np.load(npy_path)
		print("\n", npy_path, "\n", title, "\n")
		plot_heatmap(clr, title, npy_path[:-4], vmin=args.vmin, vmax=args.vmax)
	'''







