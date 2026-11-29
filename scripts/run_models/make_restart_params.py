"""
Prepare run folders for restarting model_stoch_sp_svm.py.

For each index, in the run folder '<base>-<index>' this script:
- renames the existing 'parameters.csv' to 'parameters_orig.csv' (or
  'parameters_orig_2.csv', ... if that already exists, so nothing is overwritten)
- writes a new 'parameters.csv' with Tg set to the new value and
  'restart_file' set to the existing model output, 'data/<prefix><index>.nc'
  (relative to the run folder, which is where the model script runs)

Tg is the ADDITIONAL time to run; the output is appended to the existing file.

Usage:
    python make_restart_params.py BASE INDEX [INDEX ...] --Tg 3.15e14

    e.g. python make_restart_params.py ~/data/DupuitLEMResults/stoch_sp_gam_sigma_1 0 3 7 --Tg 3.15e14

Then resubmit only those indices, e.g. sbatch --array=0,3,7 run_batch_blanca.sh ...
Options:
    --prefix    output file prefix (default 'stoch_sp_svm_', as in model_stoch_sp_svm.py)
    --backup    also copy the existing output to '<name>_pre_restart.nc'
    --dry-run   print what would be done without changing anything
"""
import argparse
import os
import shutil

import pandas


def next_free(folder, stem, ext):
    """Return 'stem.ext', or 'stem_2.ext', 'stem_3.ext', ... whichever is free."""
    path = os.path.join(folder, stem + ext)
    k = 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{stem}_{k}{ext}")
        k += 1
    return path


def make_restart_params(base, idx, Tg, prefix="stoch_sp_svm_", backup=False, dry_run=False):
    folder = f"{os.path.expanduser(base)}-{idx}"
    params_path = os.path.join(folder, "parameters.csv")
    restart_rel = os.path.join("data", f"{prefix}{idx}.nc")
    restart_abs = os.path.join(folder, restart_rel)

    if not os.path.isfile(params_path):
        raise FileNotFoundError(f"{params_path} not found")
    if not os.path.isfile(restart_abs):
        raise FileNotFoundError(f"{restart_abs} not found: nothing to restart from")

    # keep values as strings so number formatting is preserved exactly
    df = pandas.read_csv(params_path, index_col=0, dtype=str)
    col = str(idx)
    if col not in df.columns:
        raise KeyError(f"{params_path} has no column '{col}' (columns: {list(df.columns)})")
    if "Tg" not in df.index:
        raise KeyError(f"{params_path} has no 'Tg' row")

    old_Tg = df.loc["Tg", col]
    df.loc["Tg", col] = repr(float(Tg))
    df.loc["restart_file", col] = restart_rel

    orig_path = next_free(folder, "parameters_orig", ".csv")
    print(f"[{idx}] {folder}: Tg {old_Tg} -> {df.loc['Tg', col]}, restart_file={restart_rel}, "
          f"old parameters -> {os.path.basename(orig_path)}")
    if dry_run:
        return

    if backup:
        bak = next_free(os.path.dirname(restart_abs),
                        os.path.splitext(os.path.basename(restart_abs))[0] + "_pre_restart", ".nc")
        shutil.copy2(restart_abs, bak)
    os.rename(params_path, orig_path)
    df.to_csv(params_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="run folder base; folders are '<base>-<index>'")
    ap.add_argument("indices", nargs="+", type=int)
    ap.add_argument("--Tg", type=float, required=True, help="additional geomorphic time to run [s]")
    ap.add_argument("--prefix", default="stoch_sp_svm_")
    ap.add_argument("--backup", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for i in args.indices:
        make_restart_params(args.base, i, args.Tg, args.prefix, args.backup, args.dry_run)
