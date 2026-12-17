"""Check full input before fitting. Also verifies the archived sample sizes."""
from pathlib import Path
import yaml
from analyze_corrected import reference, check, T

def main():
    c = yaml.safe_load(Path("config.yaml").read_text())
    d = reference(Path("data/sequences_clean.json"), c["grid"])
    counts = (d[T].nunique(), len(d), int((d.k >= 2).sum()), int(d.stop.sum()))
    check(counts == (11592, 68494, 42161, 11592), f"Wrong sample: {counts}")
    check(d.base_uuid.nunique() == 56, "Expected 56 base arrays")
    eligible = d[d.k >= 2]
    cells = eligible.groupby(["exp","fold","stim_fold"]).stop.nunique()
    check(len(cells)==50 and cells.min()==2, "Missing outcome or fold")
    for exp, group in d.groupby("exp"):
        print(exp, "trials", int(group.stop.sum()), "states", len(group), "eligible", int((group.k >= 2).sum()))
    print("Input audit passed", counts)

if __name__ == "__main__":
    main()
