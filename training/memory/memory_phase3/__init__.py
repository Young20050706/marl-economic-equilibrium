"""Third experiment. Set the scratch root before importing the verified numerical utilities."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('MEMORY_RUN',str(Path.home()/'AppData/Local/SCFMarket/rerun_memory'))).resolve()
if any('onedrive' in part.lower() for part in ROOT.parts):raise ValueError('Choose a non-synced work directory')
os.environ['CREDIT_RUN']=str(ROOT)
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
