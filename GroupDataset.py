from torch.utils.data import IterableDataset, get_worker_info
import torch
from TriangleOps import TriangleOps


class GroupDataset(IterableDataset):

	def __init__(self, batch_size=256, total_batches=None, scale_min=0.9, scale_max=1.1, seed=12345 , device='cuda'):

		self.batch_size = batch_size
		self.total_batches = total_batches
		self.scale_min = scale_min
		self.scale_max = scale_max
		self.seed = int(seed)
		self.device = torch.device(device)


	def __iter__(self):

		info = get_worker_info()
		if info is None:
			base_seed = self.seed
		else:
			base_seed = self.seed + info.id

		gen = torch.Generator(device=self.device).manual_seed(base_seed)

		# Grab the starting triangle vertices from TriangleOps class
		base = TriangleOps.base_triangle(self.device) # (3,2)
	
		B = self.batch_size
		count = 0
		while (self.total_batches is None) or (count < self.total_batches):

			# Random sampling of rotation of base polygon and random scaling in [0.9, 1.1] and choice of group operator
			theta, scale, perm_id = TriangleOps.sample_params(
				B,
				gen,
				self.device,
				self.scale_min,
				self.scale_max
			)

			inputs = TriangleOps.transform_batch(base, theta, scale)
			targets = TriangleOps.apply_D3(inputs, perm_id, self.device)

			yield {
				"inputs": inputs, # (B,3,2)
				"targets": targets, # (B,3,2)
				"perm_id": perm_id, # (B,)
				"theta": theta, # (B,)
				"scale": scale # (B,)
			}

			count += 1




	@staticmethod
	@torch.inference_mode()
	def generate_split(n_samples, scale_min=0.9, scale_max=1.1, seed=2025, device='cpu'):
	
		'''
		Generate a validation/test split with fixed data using TriangleOps.
		Returns a dict of CPU tensors that can be saved with torch.save()
		'''

		device = torch.device(device)
		gen = torch.Generator(device=device).manual_seed(int(seed))
		
		base = TriangleOps.base_triangle(device) # (3,2)
		
		theta, scale, perm_id = TriangleOps.sample_params(
			n_samples,
			gen,
			device,
			scale_min,
			scale_max
		)

		inputs = TriangleOps.transform_batch(base, theta, scale)
		targets = TriangleOps.apply_D3(inputs, perm_id, device)

		return {
			"inputs": inputs.cpu(),
			"targets": targets.cpu(),
			"perm_id": perm_id.cpu(),
			"theta": theta.cpu(),
			"scale": scale.cpu(),
			"seed": torch.tensor([seed]).cpu()
		}







	









