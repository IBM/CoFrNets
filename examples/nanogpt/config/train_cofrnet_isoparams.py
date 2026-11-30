# train GPT-2 (124M) on OpenWebText with a CoFrNet MLP with a 2x pre-mix
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_cofrnet_isoparams.py
#
# Same as config/train_original_gpt2.py, except that each block's MLP is a CoFrNetMLP whose gated
# pre-mix widens n_embd to 2 * n_embd, with a SiLU gate, and the weights are initialized from a
# truncated normal. Attention is unchanged.

out_dir = 'out-gpt2-cofrnet-isoparams'
wandb_log = False # override via command line if you like
wandb_project = 'owt'
wandb_run_name = 'gpt2-124M-cofrnet-isoparams'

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
cofrnet_gate = 'silu'
mlp_expansion = 2.0 # the pre-mix widens n_embd to 2 * n_embd
trunc_init = True # truncated-normal init (at +/- 2 std) for Linear and Embedding weights
