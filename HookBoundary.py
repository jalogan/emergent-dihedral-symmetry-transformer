from calibration_helpers import Keep
import torch


"""
Classes to help set up hooks around 
	- encoder
	- LayerNorm 1 + Attention
	- Attention only
"""



class EncoderBoundary:
	def __init__(self, model):
		self.model = model
		self.pre_mod = model.encoder
		self.post_mod = model.encoder
	def cap_pre(self, X, gid):
		k = Keep()
		h = self.pre_mod.register_forward_pre_hook(k.pre)
		_ = self.model({"inputs": X, "perm_id": gid})
		h.remove()
		return k.x # (B, 4, d)
	def cap_post(self, X, gid):
		k = Keep()
		h = self.post_mod.register_forward_hook(k.out)
		_ = self.model({"inputs": X, "perm_id": gid})
		h.remove()
		return k.x #(B, 4, d)
	def inj_build(self, X_inj):
		def _inject(module, inp):
			return (X_inj.to(inp[0].device),)
		handle = self.pre_mod.register_forward_pre_hook(_inject)
		return handle



class LN1AttnBoundary:
	def __init__(self, model):
		self.model = model
		layer = model.encoder.layers[0]
		self.pre_mod = layer.norm1
		self.post_mod = layer.norm2
	def cap_pre(self, X, gid):
		k = Keep()
		# pre-LN1
		h = self.pre_mod.register_forward_pre_hook(k.pre)
		_ = self.model({"inputs": X, "perm_id": gid})
		h.remove()
		return k.x
	def cap_post(self, X, gid):
		k = Keep()
		# pre-LN2
		h = self.post_mod.register_forward_pre_hook(k.pre)
		_ = self.model({"inputs": X, "perm_id": gid})
		h.remove()
		return k.x
	def inj_build(self, X_inj):
		def _inject(module, inp):
			return (X_inj.to(inp[0].device),)
		handle = self.pre_mod.register_forward_pre_hook(_inject)
		return handle



class AttnBoundary:
	def __init__(self, model):
		self.model = model
		layer = model.encoder.layers[0]
		self.attn = layer.self_attn
	def cap_pre(self, X, gid):
		k = Keep()
		# attn input (post LN1)
		h = self.attn.register_forward_pre_hook(k.pre)
		_ = self.model({"inputs": X, "perm_id": gid})
		h.remove()
		return k.x
	def cap_post(self, X, gid):
		k = Keep()
		# attn output
		h = self.attn.register_forward_hook(k.out)
		_ = self.model({"inputs": X, "perm_id": gid})
		h.remove()
		return k.x
	def inj_build(self, X_inj):
		def _inject(module, inp):
			Xin = X_inj.to(inp[0].device)
			rest = inp[3:] if len(inp) > 3 else ()
			return (Xin, Xin, Xin, *rest)
		handle = self.attn.register_forward_pre_hook(_inject)
		return handle








