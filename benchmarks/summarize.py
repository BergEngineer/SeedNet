"""Generate Markdown summary from the raw CSV."""
import csv,statistics as st,collections
from pathlib import Path
def main():
    grouped=collections.defaultdict(list)
    for row in csv.DictReader(open('benchmarks/results.csv')):
        grouped[(row['model'],row['precision'])].append(row)
    lines=['| Model | Precision | Model bytes | Hidden activation bytes | Accuracy mean ± SD (%) | Median µs |',
           '|---|---|---:|---:|---:|---:|']
    for (model,precision),rows in grouped.items():
        first=rows[0];acc=[float(r['accuracy_pct']) for r in rows];sd=st.stdev(acc) if len(acc)>1 else 0
        lines.append(f"| {model} | {precision} | {first['model_data_bytes']} | {first['activation_bytes']} | {st.mean(acc):.2f} ± {sd:.2f} | {st.median(float(r['latency_us']) for r in rows):.2f} |")
    text='\n'.join(lines)+'\n';Path('benchmarks/summary.md').write_text(text);print(text)
if __name__=='__main__':main()
