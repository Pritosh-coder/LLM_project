import hashlib
import json
import zipfile

from code_watermarking.final_run.export import export_all


def test_checkpoint_and_results_zip_are_separate_and_hashed(tmp_path):
    (tmp_path/'checkpoints/selected').mkdir(parents=True)
    (tmp_path/'checkpoints/selected/state.pt').write_bytes(b'synthetic-state')
    (tmp_path/'baseline_checkpoints').mkdir()
    (tmp_path/'baseline_checkpoints/large_original.pt').write_bytes(b'original')
    (tmp_path/'run_summary.json').write_text('{"status":"partial"}')
    result=export_all(tmp_path)
    with zipfile.ZipFile(result['results']['path']) as archive:
        assert 'run_summary.json' in archive.namelist()
        assert not any('checkpoint' in name for name in archive.namelist())
        manifest=json.loads(archive.read('export_manifest.json'))
        assert hashlib.sha256(archive.read('run_summary.json')).hexdigest()==manifest['run_summary.json']['sha256']
    with zipfile.ZipFile(result['checkpoints']['path']) as archive:
        assert 'checkpoints/selected/state.pt' in archive.namelist()
        assert 'baseline_checkpoints/large_original.pt' not in archive.namelist()
