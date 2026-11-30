# train GPT-2 (124M) on OpenWebText with a non-expanding CoFrNet MLP
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_cofrnet_gpt2.py
#
# Same as config/train_original_gpt2.py, except that each block's MLP is a CoFrNetMLP whose
# gated pre-mix keeps the width at n_embd (mlp_expansion = 1.0) instead of the stock 4x
# expansion, so this model is smaller than the baseline. Attention is unchanged.

out_dir = 'out-gpt2-cofrnet'
wandb_log = False # override via command line if you like
wandb_project = 'owt'
wandb_run_name = 'gpt2-124M-cofrnet'

# these make the total batch size be ~0.5M
# 12 batch size * 1024 block size * 5 gradaccum * 8 GPUs = 491,520
batch_size = 12
block_size = 1024
gradient_accumulation_steps = 5 * 8

# this makes total number of tokens be 300B
max_iters = 600000
lr_decay_iters = 600000

# eval stuff
eval_interval = 1000
eval_iters = 200
log_interval = 10

# weight decay
weight_decay = 1e-1

# CoFrNet MLP
mlp = 'cofrnet'
cofrnet_preset = 'spectral' # or 'logexp'
cofrnet_width = 5 # number of continued fractions
cofrnet_depth = 5 # depth of each continued fraction
cofrnet_gate = 'relu'
mlp_expansion = 1.0 # non-expanding: the pre-mix stays n_embd wide
