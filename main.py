import time

import torch


def benchmark_matmul(
    n: int,
    dtype: torch.dtype = torch.float32,
    repeat: int = 10,
):
    device_cpu = torch.device("cpu")
    device_gpu = torch.device("cuda") if torch.cuda.is_available() else None

    print(f"Matrix size: {n}x{n}")
    print("----------------------------------------")

    torch.manual_seed(0)
    a_cpu = torch.randn(n, n, dtype=dtype, device=device_cpu)
    b_cpu = torch.randn(n, n, dtype=dtype, device=device_cpu)

    # --- CPU ---
    with torch.no_grad():
        for _ in range(3):
            _ = a_cpu @ b_cpu

        start = time.perf_counter()
        for _ in range(repeat):
            _ = a_cpu @ b_cpu
        end = time.perf_counter()

    cpu_ms = (end - start) / repeat * 1e3
    print(f"CPU time:    {cpu_ms:8.2f} ms")

    if device_gpu is None:
        print("GPU time:    (no CUDA device available)\n")
        return

    # --- GPU ---
    a_gpu = a_cpu.to(device_gpu, non_blocking=True)
    b_gpu = b_cpu.to(device_gpu, non_blocking=True)

    torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(3):
            _ = a_gpu @ b_gpu
        torch.cuda.synchronize()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(repeat):
            _ = a_gpu @ b_gpu
        end_event.record()

        torch.cuda.synchronize()
        gpu_ms = start_event.elapsed_time(end_event) / repeat

    print(f"GPU time:    {gpu_ms:8.2f} ms")
    print(f"Speedup:     {cpu_ms / gpu_ms:8.2f}x faster on GPU\n")


if __name__ == "__main__":
    for n in (1000, 2000, 4000, 8000):
        benchmark_matmul(n)
