import torch, math


'''

Class to define the operations for generating input and target data for group D3

Used in GroupDataset.py

'''



class TriangleOps:

	# Global variable defining class operators
	# Group operators by how the vertices (0,1,2) are changed (vertex 0 becomes vertex 1, etc.)
	group_ops = torch.tensor([ 
		[0,1,2], # e
		[1,2,0], # r
		[2,0,1], # r^2
		[0,2,1], # s
		[2,1,0], # sr
		[1,0,2]  # sr^2
	], dtype=torch.long)


	@staticmethod
	def base_triangle(device):
		# Starting vertices of the regular polygon
		sqrt3 = math.sqrt(3.0)
		return torch.tensor([
			[1.0, 0.0], 
			[-0.5, sqrt3/2.0], 
			[-0.5, -sqrt3/2.0]
		], dtype=torch.float32, device=device ) # shape (3,2)


	@staticmethod
	def sample_params(B, gen, device, scale_min=0.9, scale_max=1.1):
		# Random sampling of rotation of base polygon and random scaling in [0.9, 1.1]
		theta = 2.0 * math.pi * torch.rand(B, generator=gen, device=device) # (B,)
		scale = scale_min + (scale_max - scale_min) * torch.rand(B, generator=gen, device=device) # (B,)

		# Random choice of group operator
		# Group operators are labeled by tokens [0,5]
		pid = torch.randint(0, 6, (B,), generator=gen, device=device) # (B,)

		return theta, scale, pid


	@staticmethod
	def rotate_mats(theta):
		cos, sin = torch.cos(theta), torch.sin(theta)
		R = torch.stack([
			torch.stack([cos, -sin], dim=-1),
			torch.stack([sin, cos], dim=-1)	
		], dim=1) # (B,2,2)
		return R


	@staticmethod
	def transform_batch(base_tri, theta, scale):
		# base_tri: (3,2) or (B,3,2). We’ll broadcast to (B,3,2)
		if base_tri.dim() == 2:
			base_tri = base_tri.unsqueeze(0)  # (1,3,2)
		B = theta.shape[0]
		tri = base_tri.expand(B, -1, -1)       # (B,3,2)
		R = TriangleOps.rotate_mats(theta)     # (B,2,2)
		tri_T = tri.transpose(1, 2)            # (B,2,3)
		rotated_T = torch.bmm(R, tri_T)        # (B,2,3)
		rotated = rotated_T.transpose(1, 2)    # (B,3,2)
		scaled = rotated * scale.view(B, 1, 1) # (B,3,2)
		return scaled


	@staticmethod
	def apply_D3(inputs, perm_id, device):
		d3 = TriangleOps.group_ops.to(device)
		idx = d3[perm_id].unsqueeze(-1).expand(-1, -1, 2)
		return torch.gather(inputs, dim=1, index=idx)







