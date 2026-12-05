import torch

def print_gpu_memory():
    """打印当前 GPU 显存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 1024**3

        print(f"GPU 显存使用:")
        print(f"  已分配: {allocated:.2f} GB")
        print(f"  已缓存: {cached:.2f} GB")
        print(f"  总显存: {total:.2f} GB")
        print(f"  使用率: {allocated / total * 100:.1f}%")
    else:
        print("CUDA 不可用")

def get_optimal_batch_size(max_seq_length=128, target_memory_gb=6.0):
    base_memory = 1.5
    per_sample_memory = max_seq_length * 768 * 4 * 3 * 4 / 1024**3
    available_memory = target_memory_gb - base_memory
    optimal_batch = int(available_memory / per_sample_memory)
    return max(1, min(optimal_batch, 64))
