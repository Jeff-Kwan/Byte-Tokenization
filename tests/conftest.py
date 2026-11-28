import torch

# The suite builds many models with different windows, encodings and lengths in
# one process, which a training run never does. Give dynamo room for those
# specializations; the library keeps dynamo's default limit.
torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
