import torch, argparse, numpy as np
from compose_circuits_helpers import Keep, map_post_to_pre, accumulate_clr
from GroupNN import GroupNN
from HookBoundary import EncoderBoundary
import torch.nn as nn


"""
	Uses encoder boundary hooks and matching calibration file.
	Computes 6×6 CLR matrix (mean MSE between single-pass(g2∘g1) and composed two-pass).

	Example:

	  python3 compose_circuits_hook_enc_v2.py --model ./models/best_model.pt \
		  --calib ./models/pre_post_encoder_calibration_stats.pt \
		  --per_vertex 1 --batches 300 --batch_size 1024 --out_npy ./closure/pre_post_encoder_CLR.npy

"""


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--model', type=str, required=True, help="./models/best_model.pt")
	ap.add_argument('--calib', type=str, required=True, help="./closure/pre_post_encoder_calibration_stats_cont_closure_lat.pt")
	ap.add_argument('--out_npy', type=str, required=True, help="./closure/pre_post_encoder_CLR.npy")
	ap.add_argument('--per_vertex', type=int, default=1)
	ap.add_argument('--batches', type=int, default=300)
	ap.add_argument('--batch_size', type=int, default=1024)
	ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

	args = ap.parse_args()

	device = torch.device(args.device)
	model = GroupNN().to(device)
	state = torch.load(args.model, map_location=device)
	model.load_state_dict(state); model.eval()

	# Test removing LayerNorms and/or MLP
	#model.encoder.layers[0].norm1 = nn.Identity()
	#model.encoder.layers[0].norm2 = nn.Identity()
	#model.encoder.layers[0].mlp = nn.Identity()


	cal = torch.load(args.calib, map_location='cpu')
	boundary = EncoderBoundary(model)

	def helpers(model):
		return boundary.cap_pre, boundary.cap_post, boundary.inj_build

	clr = accumulate_clr(model, device, helpers(model), cal, per_vertex=bool(args.per_vertex),
						 batches=args.batches, batch_size=args.batch_size)
	np.save(args.out_npy, clr)
	print('Mean CLR =', float(clr.mean()))




if __name__ == '__main__':
	main()




