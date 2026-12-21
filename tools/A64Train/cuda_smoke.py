import sys, time
import torch, torchvision, torch.nn as nn
print("python", sys.version.split()[0])
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("coremltools:", __import__("coremltools").__version__)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Capability:", torch.cuda.get_device_capability(0))
    dev = torch.device("cuda")
    torch.manual_seed(0)
    conv = nn.Conv2d(5, 36, 3, padding=1).to(dev)
    x = torch.randn(4, 5, 64, 64, device=dev, dtype=torch.float16)
    conv16 = conv.to(dtype=torch.float16)
    conv16.train()
    targets = torch.randn(4, 36, 64, 64, device=dev, dtype=torch.float16)
    opt = torch.optim.Adam(conv16.parameters(), lr=1e-4, eps=1e-4)
    out = conv16(x)
    loss = (out - targets).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    fwd_finite = bool(torch.isfinite(out).all())
    grad_finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in conv16.parameters())
    print("fp16_conv_forward_finite", fwd_finite, "loss", float(loss.item()), "backward_grad_finite", grad_finite)
    times = []
    for i in range(20):
        torch.cuda.synchronize(); t0 = time.time()
        out = conv16(x)
        loss = (out - targets).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(); times.append((time.time() - t0) * 1000.0)
    print("fp16_conv_20steps_finite", bool(torch.isfinite(out).all()) and bool(torch.isfinite(loss).all()), "loss", float(loss.item()),
          "p50_ms", round(sorted(times)[len(times)//2], 3), "max_ms", round(max(times), 3))
    # kleiner 1080p-Test (forward only), um Speicher/Compat zu pruefen
    net = nn.Sequential(nn.Conv2d(5, 36, 3, padding=1), nn.ReLU(inplace=True)).to(dev).to(dtype=torch.float16).eval()
    with torch.no_grad():
        xx = torch.randn(1, 5, 540, 960, device=dev, dtype=torch.float16)
        torch.cuda.synchronize(); t0 = time.time()
        yy = net(xx)
        torch.cuda.synchronize(); ms = (time.time() - t0) * 1000.0
    print("fp16_conv_5to36_960x540_ms", round(ms, 3), "out", tuple(yy.shape), "finite", bool(torch.isfinite(yy).all()))
else:
    print("CUDA NOT AVAILABLE")
    sys.exit(2)
