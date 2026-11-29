"""Delegate to the resumable overnight launcher (--evaluate-only)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_kaggle import main
if __name__=='__main__':
    sys.argv.append('--evaluate-only')
    main()
