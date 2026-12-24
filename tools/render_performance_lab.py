"""Generate an accessible SVG from validation-selected control test data."""
import argparse,json,statistics as st
from pathlib import Path
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[1]
def render(data):
    width,height=950,465
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
    '<title id="title">SeedNet Performance Lab: validation-selected dense controls</title>',
    '<desc id="desc">Mean model data and held-out accuracy on three datasets. Compact Pair has a strong HAR storage and accuracy tradeoff; other controls can be smaller on Digits and Fashion. Host accuracy, no latency or energy claims.</desc>',
    '<rect width="950" height="465" rx="18" fill="#121b2b"/>','<g font-family="system-ui,Arial,sans-serif">']
    def label(x,y,t,size=14,color='#eaf2ff',weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(t)}</text>')
    label(30,40,'PERFORMANCE LAB  /  VALIDATION-SELECTED CONTROLS',20,weight=700)
    label(30,65,'Model data (common byte scale) · mean accuracy on independent test · three seeds',14,'#adc0d6')
    names={'pair_compact':('Compact Pair','#37d5a5'),'dense8_selected':('Dense INT8','#82adf5'),'dense4_selected':('Dense INT4','#f7b76b')}
    for j,(ds,d) in enumerate(data['datasets'].items()):
        top=104+j*110;label(30,top,{'har':'UCI HAR','digits':'Digits','fashion':'Fashion-MNIST'}[ds],17,weight=700)
        for k,(key,(name,color)) in enumerate(names.items()):
            g=[r for r in d['test'] if r['variant']==key];byte=st.mean(r['model_data_bytes'] for r in g);acc=st.mean(r['full_test_accuracy_pct'] for r in g);y=top+10+k*25
            label(30,y+14,name,13)
            out.append(f'<rect x="187" y="{y}" width="{byte/5000*545:.2f}" height="15" rx="4" fill="{color}"/>')
            label(744,y+13,f'{byte:,.0f} B',13,color,700)
            label(835,y+13,f'{acc:.2f}%',13)
    label(30,449,'Data bytes ≠ full flash/SRAM. Controls chosen on training validation; physical timing pending.',13,'#adc0d6')
    out.append('</g></svg>')
    return '\n'.join(out)+'\n'
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=ROOT/'benchmarks/accuracy_matched.json');p.add_argument('--out',type=Path,default=ROOT/'docs/assets/performance-lab.svg');a=p.parse_args()
    a.out.write_text(render(json.loads(a.input.read_text())))
if __name__=='__main__':main()
