import torch
import torch.nn as nn




class GroupNN(nn.Module):

	"""
	1-layer TransformerEncoder, 1 head.
	- 4 tokens total: v1, v2, v3, group op token
	- Each vertex token: 2D coords --> project to d_model
	- group operator token: index --> embedding --> d_model
	- Decode only first 3 tokens back to 2D coords.

	d_model = internal feature size per token,
	n_head = number of attention heads (keep 1 for interpretability),
	dim_feedforward = width of the MLP inside each transformer block,
	op_vocab = number of possible group operations (6 for D3).

	"""


	def __init__(self, d_model=64, n_head=1, dim_feedforward=128, dropout=0.0, op_vocab=6):
		super().__init__()

		self.d_model = d_model

		# input vertices
		# Each vertex token starts as 2D coord and is projected to hidden size d_model
		# Like token embedding in NLP (but here linear projection from coords)
		self.vert_in = nn.Linear(2, d_model)

		# Group op given as integer
		# learns d_model dimensional vector for each group op
		self.op_embed = nn.Embedding(op_vocab, d_model)

		# position embedding to differentiate token roles
		self.pos_embed = nn.Parameter(torch.zeros(1, 4, d_model))
		nn.init.trunc_normal_(self.pos_embed, std=0.02)

		self.skip_proj = nn.Linear(2, 2, bias=False)
		nn.init.eye_(self.skip_proj.weight)

		# Single transformer layer (self-attention and feed-forward)
		# and wraps it in an encoder stack of 1 layer
		# encoder over nn.Transformer because it only needs 1 self-attention block
		# LayerNorm, Self-Attention, add residual
		# LayerNorm, FF (Linear d_model -> dim_feedforward, Linear dim_feedforward -> d_model), add residual
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward,
			dropout=dropout, batch_first=True, norm_first=True
		)
		# Stack num_layers of identical encoder_layer
		self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

		# output predicted vertices
		# project d_model dimensional hidden vector for each group op down to 2D coords (x,y)
		self.vert_out = nn.Linear(d_model, 2)



	def forward(self, batch):

		verts = batch["inputs"]		# (B,3,2)
		op_id = batch["perm_id"]	# (B,)

		# project each vertex coord to a d_model-dim token embedding
		v_tok = self.vert_in(verts) # (B,3,d_model)

		# Look up the embedding for each group op
		g_tok = self.op_embed(op_id) # (B,d_model)
		# add dim so we can concat with vertices
		g_tok = g_tok.unsqueeze(1) # (B,1,d_model)

		# concat 3 vertex tokens and single group token
		tokens = torch.cat([v_tok, g_tok], dim=1)  # (B,4,d_model)

		# Add positions
		tokens = tokens + self.pos_embed             # (B,4,d_model) + (1,4,d_model)

		# run the 4 tokens through the transformer encoder
		h = self.encoder(tokens)		# (B,4,d_model)

		# throw away the last token (group token output) and keep only three vertex embeddings
		v_out = h[:, :3, :]				# (B,3,d_model)

		# project each vertex back to 2D
		#pred = self.vert_out(v_out)		# (B,3,2)
		pred = self.vert_out(v_out) + self.skip_proj(verts)  # (B,3,2)
		return pred

