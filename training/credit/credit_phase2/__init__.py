"""Two-firm trade credit experiments."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('CREDIT_RUN',str(Path.home()/'AppData/Local/SCFMarket/rerun_credit'))).resolve()
if any('onedrive' in p.lower() for p in ROOT.parts):
    raise ValueError('Choose an experiment workspace outside OneDrive')
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
for k,v in [('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','mpl'),('CUDA_CACHE_PATH','cuda'),('TEMP','tmp'),('TMP','tmp'),('TORCH_HOME','torch')]:
    folder=ROOT/'cache'/v
    folder.mkdir(parents=True,exist_ok=True)
    os.environ[k]=str(folder)
import tempfile
tempfile.tempdir=str(ROOT/'cache/tmp')
