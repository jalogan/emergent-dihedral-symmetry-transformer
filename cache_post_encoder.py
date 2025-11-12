import os
import torch
import torch.nn as nn
from GroupNN import GroupNN
from GroupDataset import GroupDataset
from calibration_helpers import Keep
import argparse


'''
Dump the activations (B, 4, d_model) right after the encoder transformer for each vertex and each operator for many triangle samples.

Used for analysis and plotting
'''

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")




def cache_post_encoder(model_path, out_path, total_batches=1000, batch_size=1024):

	os.makedirs(os.path.dirname(out_path), exist_ok=True)

	# Load NN
	model = GroupNN().to(device)
	# Load model weights
	state = torch.load(model_path, map_location=device)
	model.load_state_dict(state)
	# put model in evaluation mode
	model.eval()
	# stop computing gradients on parameters
	for p in model.parameters():
		p.requires_grad_(False)

	# Set up handle to run after the encoder in GroupNN.forward()
	keeper = Keep()
	h_post = model.encoder.register_forward_hook(keeper.out)

	vert_vecs = [[] for _ in range(4)]
	perm_ids = []

	# Run many triangle examples through the model and collect
	# the activation vectors after the self.encoder
	with torch.no_grad():
		ds = GroupDataset(batch_size=batch_size, total_batches=total_batches, device=device.type)
		for batch in ds:
			X = batch["inputs"].to(device)
			g = batch["perm_id"].to(device)

			_ = model({"inputs":X, "perm_id":g})

			# hook the tensor (B, 4, d)			
			H = keeper.x
			assert H is not None, "hook did not get activations"
			
			# separate the 4 components in dim=1 into (B,d) tensors for that component
			# Needed to save the result for each vert separately
			for s in range(4):
				vert_vecs[s].append(H[:,s,:].cpu())
			perm_ids.append(g.cpu())

	# put all results for the same vert together
	vert_tensors = [torch.cat(vec, dim=0) for vec in vert_vecs]
	perm_ids = torch.cat(perm_ids, dim=0)
	
	torch.save({
		"vert0": vert_tensors[0],
		"vert1": vert_tensors[1],
		"vert2": vert_tensors[2],
		"op": vert_tensors[3],
		"perm_id": perm_ids,
		"meta": {"boundary":"post_encoder", "d_model":H.shape[-1]}
	}, out_path)


	# remove handle after finished collecting activation vectors
	h_post.remove()





if __name__=="__main__":

	ap = argparse.ArgumentParser()
	ap.add_argument('--model', type=str, default="./models/best_model.pt")
	ap.add_argument('--out', type=str, default="./models/SAE/post_encoder_cache_for_sae.pt")
	ap.add_argument('--total_batches', type=int, default=1200)
	ap.add_argument('--batch_size', type=int, default=1024)
	args = ap.parse_args()

	
	cache_post_encoder(
		args.model,
		args.out,
		args.total_batches,
		args.batch_size
	)





