import time
import torch
from util.slconfig import SLConfig
from models.registry import MODULE_BUILD_FUNCS
from util.misc import NestedTensor
from fvcore.nn import FlopCountAnalysis

# ===============================
# 基本配置
# ===============================
DEVICE = "cuda"
DTYPE = torch.float32      # 如果想测 AMP，可改成 float16
BATCH_SIZE = 1
CHANNELS = 3200            # 你的特征维度
# T = 100                    # temporal length
T_LIST = [100, 200, 400, 800, 1600]
WARMUP = 20
ITERS = 100


# ===============================
# 构建模型
# ===============================
def build_model(config_file, modelname):
    cfg = SLConfig.fromfile(config_file)
    args_dict = cfg._cfg_dict.to_dict()

    class Args: pass
    args = Args()
    for k, v in args_dict.items():
        setattr(args, k, v)

    args.modelname = modelname
    model, _, _ = MODULE_BUILD_FUNCS.get(modelname)(args)
    model = model.to(DEVICE)
    model.eval()
    return model


# ===============================
# 构造固定输入
# ===============================
# def build_fake_input():
#     feat = torch.randn(
#         BATCH_SIZE, CHANNELS, T,
#         device=DEVICE, dtype=DTYPE
#     )
#     mask = torch.zeros(BATCH_SIZE, T, dtype=torch.bool, device=DEVICE)

#     samples = NestedTensor(feat, mask)

#     info = [{
#         "fps": torch.tensor(30.0, device=DEVICE),
#         "stride": torch.tensor(16.0, device=DEVICE),
#         "feature_duration": torch.tensor(float(T), device=DEVICE),
#     }]
#     return samples, info


# ===============================
# 推理速度测试
# ===============================
@torch.no_grad()
def benchmark_latency(model, samples, info):
    torch.cuda.synchronize()

    # warmup
    for _ in range(WARMUP):
        _ = model(samples, info)
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(ITERS):
        _ = model(samples, info)
    torch.cuda.synchronize()
    end = time.time()

    avg_time = (end - start) / ITERS
    return avg_time

@torch.no_grad()
def benchmark_encoder_latency(model, T):
    encoder = model.transformer.encoder
    encoder.eval()

    x = torch.randn(1, T, model.transformer.d_model, device=DEVICE)
    mask = torch.zeros(1, T, dtype=torch.bool, device=DEVICE)

    torch.cuda.synchronize()
    for _ in range(WARMUP):
        _ = encoder(x, mask)
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(ITERS):
        _ = encoder(x, mask)
    torch.cuda.synchronize()
    end = time.time()

    return (end - start) / ITERS


# ===============================
# FLOPs 测试（fvcore）
# ===============================
def benchmark_flops(model, samples, info):
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, (samples, info))
        return flops.total()
    except Exception as e:
        print("FLOPs analysis failed:", e)
        return None
    
@torch.no_grad()
def benchmark_encoder_flops(model):
    # 构造 encoder 输入
    x = torch.randn(1, 100, model.transformer.d_model).cuda()   # (B, T, C)
    mask = torch.zeros(1, 100, dtype=torch.bool).cuda()

    encoder = model.transformer.encoder
    encoder.eval()

    flops = FlopCountAnalysis(encoder, (x, mask))
    print(f"Encoder FLOPs: {flops.total() / 1e9:.2f} GFLOPs")


# ===============================
# 主流程
# ===============================
def main():
    config_file = "config/digit/internvideo2/thumos14.py"

    model_names = {
        "DiGIT-baseline": "digit",
        "Mamba-only": "digit_mamba",
        "GatedConv-Mamba": "digit_gatedconv_mamba",
        "GatedConv_MSmamba": "digit_gatedconv_MSmamba",
        # "DiGIT+Mamba": "digit_mamba_hybrid",
    }

    # T_LIST = [100, 200, 400, 800]

    print("=" * 70)
    print(f"Encoder latency benchmark")
    print(f"B={BATCH_SIZE}, C={CHANNELS}, dtype={DTYPE}")
    print(f"T sweep: {T_LIST}")
    print("=" * 70)

    results = {}

    for name, modelname in model_names.items():
        print(f"\n>>> Building model: {name} ({modelname})")
        model = build_model(config_file, modelname)

        results[name] = {}

        for T_cur in T_LIST:
            latency = benchmark_encoder_latency(model, T_cur)
            results[name][T_cur] = latency * 1000  # ms

            print(
                f"[{name}] T={T_cur:4d} | "
                f"Encoder latency: {latency * 1000:.2f} ms"
            )

    print("\n" + "=" * 70)
    print("Summary (ms):")
    print("=" * 70)
    for name in results:
        print(f"\n{name}:")
        for T_cur, lat in results[name].items():
            print(f"  T={T_cur:4d}: {lat:.2f} ms")
    print("Done")


if __name__ == "__main__":
    main()
