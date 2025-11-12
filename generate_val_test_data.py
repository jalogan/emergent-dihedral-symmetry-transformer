import torch, os
from GroupDataset import GroupDataset


'''

This only needs to be run once to generate the fixed data to be used to evaluate the model

'''

outdir = "./val_test_split/"

val = GroupDataset.generate_split(n_samples=10_000, seed=2025, device='cpu')
test = GroupDataset.generate_split(n_samples=10_000, seed=4242, device='cpu')

os.makedirs(outdir, exist_ok=True)
torch.save(val, outdir+"val.pt")
torch.save(test, outdir+"test.pt")






