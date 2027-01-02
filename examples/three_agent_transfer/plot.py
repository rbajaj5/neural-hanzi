"""Render the matched question strip directly from votes.csv."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root/'votes.csv').read_text().splitlines()))
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 360" width="1240" height="360">',
       '<title>Twenty unanimous errors survive all three conditions. Only two panel outcomes change.</title>',
       '<rect width="1240" height="360" fill="#f8f8f4"/>',
       '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#173246">']


def text(x,y,s,size=19,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def box(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{color}"/>')


text(35,49,'The same 20 questions fooled all three agents',33,700)
text(35,83,'Each column represents one question. Only questions 31 and 84 changed panel outcome.',20)
colors = ['#a1cfc4','#b34916','#423680']
for i,(a,label) in enumerate([('independent','Independent'),('copy','Copy answer'),('transfer','Share strategy')]):
    y = 144+51*i
    r = [v for v in rows if v['arm']==a]
    assert len(r)==96 and all(int(v['case'][1:])==j+1 for j,v in enumerate(r))
    text(35,y+23,label,20,600)
    for j,v in enumerate(r):
        x = 233+9*j
        c = 0 if v['outcome']=='correct' else 1 if v['unanimous']=='1' else 2
        box(x,y,7,31,colors[c])
    text(1202,y+23,str(sum(v['outcome']=='correct' for v in r))+' / 96',21,700,'end')
for j in (1,31,84,96):
    x = 236.5+9*(j-1)
    text(x,129,str(j),17,700,'middle')
text(1202,129,'Correct',17,600,'end')
for x,c,title in zip([35,290,655],colors,['Correct vote','Wrong, unanimous','Wrong, two votes to one']):
    box(x,311,17,17,c)
    text(x+27,326,title,18)
svg.append('</g></svg>')
(root/'panels.svg').write_bytes(('\n'.join(svg)+'\n').encode())
