import tempfile,unittest
from pathlib import Path
from tools.energy_report import read_labels,integrate
class TestEnergyReport(unittest.TestCase):
 def test_constant_power(self):
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp);trace=p/'trace.csv';log=p/'serial.txt'
   trace.write_text('t_s,v_v,i_a,trigger\n'+'\n'.join(f'{k/1000},3.3,0.1,{int(5<=k<25)}' for k in range(31))+'\n')
   log.write_text('WINDOW,har_11_pair,inference,0,100\nEND,inference,0,20000,0\n')
   r=integrate(trace,read_labels(log))
   self.assertAlmostEqual(r['windows'][0]['energy_j'],0.0066)
   self.assertAlmostEqual(r['summary'][0]['mean_uj_per_call'],66)
   self.assertAlmostEqual(r['windows'][0]['mean_power_mw'],330)
   log.write_text('WINDOW,har_11_pair,inference,0,100\nEND,inference,0,100000,0\n')
   with self.assertRaises(ValueError):integrate(trace,read_labels(log))
 def test_capture_must_begin_low(self):
  with tempfile.TemporaryDirectory() as temp:
   trace=Path(temp)/'trace.csv';trace.write_text('t_s,v_v,i_a,trigger\n0,3.3,0.1,1\n')
   with self.assertRaises(ValueError):integrate(trace,[])
 def test_incomplete_labels(self):
  with tempfile.TemporaryDirectory() as temp:
   log=Path(temp)/'log.txt';log.write_text('WINDOW,har_11_pair,inference,0,100\n')
   with self.assertRaises(ValueError):read_labels(log)
