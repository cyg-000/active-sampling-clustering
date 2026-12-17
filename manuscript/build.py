from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
for i in range(1,6):
    if i==2 and not (root/"data").is_dir():
        raise SystemExit("Figure 1 complete. Supply local inputs for Figures 2–5 as described in INPUTS.md.")
    print(f"Rendering Figure {i}",flush=True)
    subprocess.run([sys.executable,str(root/"scripts"/f"figure{i}.py")],check=True,cwd=root,env=dict(os.environ,MPLBACKEND="Agg"))
    for ext in ("png","svg","pdf"):
        if (root/"rebuilt"/f"Figure{i}.{ext}").stat().st_size<1000:
            raise RuntimeError(f"Missing output for Figure {i}")
