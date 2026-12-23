"""Aggregate committed integer benchmark CSVs; accuracy SD across three training seeds."""
import csv,statistics
from collections import defaultdict
from pathlib import Path

def main():
    for ds in ('digits','fashion'):
        groups=defaultdict(list)
        with open(Path(__file__).parent/f'integer_{ds}.csv') as f:
            for row in csv.DictReader(f):groups[row['model']].append(row)
        print('\n'+ds+'\nmodel | bytes | accuracy mean±SD | latency median us | branchless median us')
        for name,rows in groups.items():
            acc=[float(r['accuracy_integer_pct']) for r in rows]
            print(f'{name} | {rows[0]["model_data_bytes"]} | {statistics.mean(acc):.2f}±{statistics.stdev(acc) if len(acc)>1 else 0:.2f} | {statistics.median(float(r["latency_us"]) for r in rows):.2f} | {statistics.median(float(r["latency_branchless_us"]) for r in rows):.2f}')
if __name__=='__main__':main()
