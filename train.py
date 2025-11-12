import os, torch, argparse
from torch.utils.data import DataLoader, TensorDataset
from GroupDataset import GroupDataset
from GroupNN import GroupNN



def get_model(device):
	model = GroupNN(d_model=64, n_head=1, dim_feedforward=128, dropout=0.0, op_vocab=6)
	model.to(device)
	opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
	return model, opt


def train(args, train_loader, val_loader, device):

	# Set random seed for reproducibility
	torch.manual_seed(args.seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(args.seed)

	# Make instances of the model and optimizer
	model, opt = get_model(device)

	# Use mean-squared error loss function
	loss_fn = torch.nn.MSELoss()

	# Training Loop
	best_val = float("inf")

	for epoch in range(args.num_epochs):
		model.train()
		running = 0.0
		for step, batch in enumerate(train_loader):
			opt.zero_grad()
			pred = model(batch)
			loss = loss_fn(pred, batch["targets"])
			loss.backward()
			opt.step()
			running += loss.item()

		# Validation
		model.eval()
		with torch.no_grad():
			val_loss = 0.0
			for xb, yb, op in val_loader:
				batch = {
					"inputs": xb.to(device),
					"targets": yb.to(device),
					"perm_id": op.to(device)
				}
				pred = model(batch)
				val_loss += loss_fn(pred, batch["targets"]).item()
		val_loss /= len(val_loader)

		print(f"Epoch {epoch+1}/{args.num_epochs} | train_loss={running/max(1,step+1):.6f} | val_loss={val_loss:.6f}")
		if val_loss < best_val:
			best_val = val_loss
			torch.save(model.state_dict(), args.outdir+"best_model.pt")
			print(f"Saved new best model (val_loss={best_val:.6f})")
						
	# Save the final model
	torch.save(model.state_dict(), args.outdir+"final_model.pt")





if __name__=="__main__":

	# Parse command-line args
	parser = argparse.ArgumentParser()
	parser.add_argument("--batch_size", type=int, default=512)
	parser.add_argument("--total_batches", type=int, default=1000)
	parser.add_argument("--seed", type=int, default=12345)
	parser.add_argument("--num_workers", type=int, default=0)
	parser.add_argument("--num_epochs", type=int, default=20)
	parser.add_argument("--outdir", type=str, default="./models/")
	
	args = parser.parse_args()

	os.makedirs(args.outdir, exist_ok=True)

	# Set device to try to use GPU
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	# Generate stream of training data
	train_ds = GroupDataset(batch_size=args.batch_size, total_batches=args.total_batches, device=device, seed=args.seed)
	train_loader = DataLoader(train_ds, batch_size=None, num_workers=args.num_workers)

	# Load validation data
	val = torch.load("./val_test_split/val.pt", map_location='cpu')#, weights_only=True)
	val_ds = TensorDataset(val["inputs"], val["targets"], val["perm_id"])
	val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

	# Call training loops
	train(args, train_loader, val_loader, device)






