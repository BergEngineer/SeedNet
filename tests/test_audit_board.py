import tempfile,unittest
from pathlib import Path
from tools.audit_board import audit
ROOT=Path(__file__).resolve().parents[1]/'benchmarks'
class TestBoardAudit(unittest.TestCase):
 def test_archived_speed_lab(self):
  r=audit(ROOT/'pair_schedule_esp32s3_2026-12-24.csv',ROOT/'pair_schedule_board_metadata.json',ROOT/'pair_schedule_esp32s3_2026-12-24_metadata.txt')
  self.assertEqual((r['profiles'],r['exact_sample_comparisons']),(63,8736))
  self.assertAlmostEqual(r['summary']['fashion']['pair_batch']['mean_change_vs_pair_pct'],-20.245978737588278)
 def test_archived_performance_lab(self):
  r=audit(ROOT/'performance_lab_esp32s3_2026-12-24.csv',ROOT/'performance_lab_board_metadata.json',ROOT/'performance_lab_esp32s3_2026-12-24_metadata.txt')
  self.assertEqual((r['profiles'],r['exact_sample_comparisons']),(99,13728))
  self.assertAlmostEqual(r['summary']['fashion']['pair_direct_compact']['mean_change_vs_pair_pct'],-36.837200766685044)
  self.assertAlmostEqual(r['summary']['digits']['pair_fast']['mean_latency_us'],9.859)
 def test_tampered_parity(self):
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'data.csv';lines=(ROOT/'pair_schedule_esp32s3_2026-12-24.csv').read_text().splitlines()
   r=lines[1].split(',');r[7]='0';lines[1]=','.join(r);f.write_text('\n'.join(lines)+'\n')
   with self.assertRaises(ValueError):audit(f,ROOT/'pair_schedule_board_metadata.json')
