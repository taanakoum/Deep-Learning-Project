"""Ruche GPU acceptance (gpu_test, a few minutes): CUDA works, a NeuMF step trains on the GPU, GPU and CPU give the same
scores for the same weights, and the unit tests pass in this environment. Exit code != 0 on any failure."""
import subprocess, sys, torch
from pathlib import Path
from models import NeuMF
assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.randn(512, 512, device="cuda"); print("matmul ok", float((x @ x).sum()))
torch.manual_seed(0); m = NeuMF(100, 200, 32, 64).cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
u, i = torch.randint(0, 100, (4096,), device="cuda"), torch.randint(0, 200, (4096,), device="cuda"); y = torch.rand(4096, device="cuda").round()
for _ in range(20): l = torch.nn.functional.binary_cross_entropy_with_logits(m(u, i), y); opt.zero_grad(); l.backward(); opt.step()
m.eval()
with torch.no_grad(): g = m(u, i).cpu(); c = m.cpu()(u.cpu(), i.cpu())
print("train ok, loss %.4f, GPU vs CPU max diff %.2e" % (l.item(), (g - c).abs().max()))
assert (g - c).abs().max() < 1e-4
root = Path(__file__).resolve().parents[1]; bad = 0
for t in sorted((root / "tests").glob("test_*.py")):
    r = subprocess.run([sys.executable, "-W", "ignore", str(t)], cwd=root, capture_output=True, text=True)
    print(t.name, "OK" if r.returncode == 0 else "FAILED\n" + r.stderr[-2000:]); bad += r.returncode != 0
sys.exit(1 if bad else 0)
