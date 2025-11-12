import torch, argparse
from pathlib import Path
from calibration_helpers import Keep, try_get_batch, save_calibration
from GroupNN import GroupNN
from HookBoundary import EncoderBoundary



'''
	This collects stats (mean and std) about the distribution of activation vectors
	both before and after the chosen circuit (here self.encoder).

	This is used to re-normalize an incoming vector to have the same distribution shape
	that is expected by the circuit when we do composition. The output of the first circuit
	becomes the input to the next circuit, so we re-normalize the first output before
	passing it through the next circuit.

	This script (calibration_encoder.py) collects statistics (mean and std) 
	of the circuit’s activation vectors, both before and after the circuit.

	These statistics describe the distribution of activations that the circuit normally 
	produces and expects.

	In the composition process (compose_circuits_hook_enc_v2.py), these stored stats are 
	used to re-normalize an activation (the output from the first circuit) so that it matches 
	the expected distribution (mean and std) of inputs to the next copy of the circuit.

	This ensures that when circuits are composed (e.g., output of circuit 1 becomes input of circuit 2), 
	the activations remain on the same statistical scale that the network was trained on.


	Pre = pre-encoder (register_forward_pre_hook on model.encoder)
	Post = post-encoder (register_forward_hook on model.encoder)
	Saves pooled and per-slot stats.

	Example run:

	  python3 calibration_encoder.py --model ./models/best_model.pt \
		  --out ./models/pre_post_encoder_calibration_stats.pt \
		  --batches 500 --batch_size 1024 --device cuda

'''



def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--model', type=str, required=True, help="./models/best_model.pt")
	ap.add_argument('--out', type=str, required=True, help="./closure/pre_post_encoder_calibration_stats.pt")
	ap.add_argument('--batches', type=int, default=500)
	ap.add_argument('--batch_size', type=int, default=1024)
	ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
	args = ap.parse_args()

	device = torch.device(args.device)

	# Load NN and model weights
	model = GroupNN().to(device)
	state = torch.load(args.model, map_location=device)
	model.load_state_dict(state)
	
	model.eval()

	boundary = EncoderBoundary(model)
	pre_feats = []
	post_feats = []

	with torch.no_grad():
		for _ in range(args.batches):
			X = try_get_batch(device, batch_size=args.batch_size)
			B = X.shape[0]
			gid = torch.randint(0,6,(B,), device=device)
			pre = boundary.cap_pre(X, gid)   # (B,4,d)
			post= boundary.cap_post(X, gid)  # (B,4,d)
			pre_feats.append(pre.cpu())
			post_feats.append(post.cpu())

	# concat all tensors for pre and post handles
	pre = torch.cat(pre_feats, dim=0)   # (N,4,d)
	post= torch.cat(post_feats, dim=0)  # (N,4,d)

	# pooled over the first 3 slots only
	pre_pool = pre[:, :3, :].reshape(-1, pre.shape[-1])
	post_pool= post[:, :3, :].reshape(-1, post.shape[-1])

	pre_pool_mu, pre_pool_std = pre_pool.mean(0), pre_pool.std(0).clamp_min(1e-6)
	post_pool_mu,post_pool_std= post_pool.mean(0), post_pool.std(0).clamp_min(1e-6)

	# per-slot (3 vertex rows)
	pre_slots_mu = pre[:, :3, :].mean(dim=0)   # (3,d)
	pre_slots_std= pre[:, :3, :].std(dim=0).clamp_min(1e-6)
	post_slots_mu= post[:, :3, :].mean(dim=0)  # (3,d)
	post_slots_std=post[:, :3, :].std(dim=0).clamp_min(1e-6)

	meta = {"boundary":"encoder", "pre":"PRE-encoder", "post":"POST-encoder"}
	save_calibration(args.out, pre_pool_mu, pre_pool_std, post_pool_mu, post_pool_std,
					 pre_slots_mu, pre_slots_std, post_slots_mu, post_slots_std, meta)




if __name__ == '__main__':
	main()




