"""Apply a candidate patch only to a temporary dev copy; no evaluation inputs or driver."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
source = here.parent / 'tools'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--original', action='store_true', help='reproduce the pre-patch contract failure')
args = parser.parse_args()
manifest = json.loads((source/'freeze_manifest.json').read_text())['files']
files = ['public.py','generate.py','score.py','oracle.py','verify_replay.py','policies.py','test_b3.py',
         'experiment_config.json','data/dev_smoke_inputs.jsonl','data/dev_smoke_gold.jsonl',
         'data/donors_public.jsonl','data/donor_gold.jsonl']
with tempfile.TemporaryDirectory(prefix='b3-dev-contract-') as scratch:
    work = Path(scratch)
    (work/'data').mkdir()
    for name in files:
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f'Frozen file changed: {name}')
        shutil.copy2(source/name,work/name)
    shutil.copy2(here/'test_contract.py',work/'test_contract.py')
    if not args.original:
        subprocess.run(['git','apply','--no-index',str(here/'fix-exemplar.patch')],cwd=work,check=True)
    tests = ['test_contract'] if args.original else ['test_contract','test_b3']
    result = subprocess.run([sys.executable, '-B', '-m', 'unittest', '-v', *tests],cwd=work)
    sys.exit(result.returncode)
