import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


'''
sparse autoencoder to expand the activations from the Group model into a larger space to identify features

Decoder columns will be the (k_lat) feature vectors in the original hidden space.

We train a SAE for each vertex (0,1,2)

We keep only the top K features and zero the rest

use_topk is left as a variable in case we want to add other methods
'''


class LinearSAE(nn.Module):

	def __init__(self, d_model, k_lat, use_topk=True, k_active=3):
		super().__init__()
	
		self.use_topk = use_topk
		self.k_active = k_active

		self.enc = nn.Linear(d_model, k_lat, bias=False)
		self.dec = nn.Linear(k_lat, d_model, bias=False)



	def forward(self, h):

		h_lat = self.enc(h)
		
		# Choose whether to use top k components
		if self.use_topk:
			# How many components to keep, max=self.k_active
			k = min(self.k_active, h_lat.shape[1])
			# Get the indices of largest k per row
			idx = torch.topk(h_lat, k, dim=1).indices
			# Mask to keep only indices of largest k
			mask = torch.zeros_like(h_lat).scatter_(1, idx, 1.0)
			# Use mask to zero out all components other than top k
			h_lat = h_lat * mask

		# Decode
		h_out = self.dec(h_lat)

		return h_out, h_lat


	def encode(self, h):
		h_lat = self.enc(h)
		
		# Choose whether to use top k components
		if self.use_topk:
			# How many components to keep, max=self.k_active
			k = min(self.k_active, h_lat.shape[1])
			# Get the indices of largest k per row
			idx = torch.topk(h_lat, k, dim=1).indices
			# Mask to keep only indices of largest k
			mask = torch.zeros_like(h_lat).scatter_(1, idx, 1.0)
			# Use mask to zero out all components other than top k
			h_lat = h_lat * mask

		return h_lat





def train_sae_vertex(path, vert_key, out_path, k_lat=256, k_active=3, epochs=20, bs=1024, lr=1e-3, wd=1e-4, use_topk=True):


	# Load activations for this vertex
	data = torch.load(path, map_location="cpu")
	H = data[vert_key]

	# Possible Z-score to normalize input data
	mu = H.mean(dim=0, keepdim=True)
	sigma = H.std(dim=0, keepdim=True).clamp_min(1e-6)
	H = (H - mu) / sigma

	d_model = H.shape[1]


	ds = DataLoader(TensorDataset(H), batch_size=bs, shuffle=True, drop_last=True)	

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	sae = LinearSAE(d_model, k_lat, use_topk=use_topk, k_active=k_active).to(device)
	opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=wd)

	# Train
	for epoch in range(1, epochs+1):
		total_loss=0.0
		for (h,) in ds:
			h = h.to(device)
			h_out, h_lat = sae(h)
			recon = F.mse_loss(h_out, h)
			loss = recon

			opt.zero_grad()
			loss.backward()
			opt.step()

			total_loss += loss.item()

		print(f"{vert_key} | epoch {epoch} | loss {total_loss/len(ds):.6f}")


	torch.save({
		"state_dict":sae.state_dict(),
		"mu":mu,
		"sigma":sigma
	}, out_path)









if __name__=="__main__":

	cache = "./models/SAE/post_encoder_cache_for_sae.pt"
	use_topk = True
	num_epochs = 50

	train_sae_vertex(cache, "vert0", "./models/SAE/post_encoder_sae_vert0.pt", use_topk=use_topk, epochs=num_epochs)
	train_sae_vertex(cache, "vert1", "./models/SAE/post_encoder_sae_vert1.pt", use_topk=use_topk, epochs=num_epochs)
	train_sae_vertex(cache, "vert2", "./models/SAE/post_encoder_sae_vert2.pt", use_topk=use_topk, epochs=num_epochs)
	train_sae_vertex(cache, "op", "./models/SAE/post_encoder_sae_op.pt", use_topk=use_topk, epochs=num_epochs)





