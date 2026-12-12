"""Deterministic SVG of measured test points and a registered allocation."""
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report import read,observations,R
from solver import NAMES,BUDGETS

def render():
    reg,_,test=observations()
    p=read(R/'fisher_plans.json')['f235']
    names=[a+str(b) for a in 'fos' for b in BUDGETS]+['p-tuned-64','p-small-32','d235','r225']
    limit=10*math.ceil((max(test[n]['ppl'] for n in names)+3)/10)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="765" viewBox="0 0 1080 765" role="img">',
         '<title>Test perplexity by projection budget and the F235 allocation</title>',
         '<rect width="1080" height="765" fill="#fbfcfe"/>',
         '<g font-family="system-ui,sans-serif" font-size="15" fill="#162a40">']
    def text(x,y,s,anchor='start',weight=450,sz=15):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-weight="{weight}" font-size="{sz}" text-anchor="{anchor}">{s}</text>')
    def line(a,b,c,d,color='#dae1ea',width=1,extra=''):
        svg.append(f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{color}" stroke-width="{width}" {extra}/>')
    def rect(x,y,w,h,colour,tip=''):
        svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="2" fill="{colour}"><title>{tip}</title></rect>')
    def xpos(rate):
        return 90+(rate-2.0)*1080
    def ypos(ppl):
        return 374-290*(ppl-30)/(limit-30)
    def point(n):
        return xpos(reg['arms'][n]['wire']['bpw']),ypos(test[n]['ppl'])
    text(40,41,'Held-out perplexity',weight=720,sz=25)
    text(1040,40,'32 windows  /  4,064 labels  /  FP32 activations',anchor='end')
    for tick in range(40,limit+1,max(10,10*math.ceil((limit-30)/80))):
        y=ypos(tick)
        line(90,y,950,y)
        text(72,y+5,str(tick),'end')
    for tick in BUDGETS:
        x=xpos(tick/100)
        line(x,83,x,374)
        text(x,399,f'{tick/100:.2f}','middle')
    text(965,399,'bpw')
    for number,desc in [(55,'Target'),(test['fp32']['ppl'],'FP32')]:
        y=ypos(number)
        line(90,y,950,y,'#65768e',1.5,'stroke-dasharray="5 5"')
        text(961,y+4,desc+' '+f'{number:g}' if desc=='Target' else f'FP32 {number:.1f}',sz=13)
    legend=[('#12635e','Calibration F'),('#355aba','Validation O'),('#bd471a','Scalar S'),('#293952','Uniform'),('#893885','Diagonal D'),('#976005','Retry R')]
    for j,(colour,label) in enumerate(legend):
        xx=72+166*j
        rect(xx,426,14,14,colour)
        text(xx+21,439,label)
    for j,group in enumerate([[a+str(b) for b in BUDGETS] for a in 'fos']+[['p-tuned-64','p-small-32'],['d235'],['r225']]):
        colour=legend[j][0]
        prev=None
        for name in group:
            x,y=point(name)
            if prev and j<3:
                line(*prev,x,y,colour,2.6)
            tip=f"{name}  {test[name]['ppl']:.4f}"
            if j<3:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colour}" stroke="white" stroke-width="1.5"><title>{tip}</title></circle>')
            else:
                rect(x-5,y-5,10,10,colour,tip)
            prev=x,y
    line(40,465,1040,465)
    text(40,505,'Primary allocation',weight=720,sz=23)
    text(1040,503,f"F235  /  {p['wire']['bpw']:.6f} bpw including tags",'end')
    colours=['#d6e4f5','#edab47','#12635e']
    for j,n in enumerate(NAMES):
        y=528+23*j
        text(94,y+15,n,'end')
        for l in range(30):
            tier=p['tags'][l*7+j]
            x=110+l*31
            rect(x,y,28,20,colours[tier],f'Layer {l}, {n}, tag {tier}')
            if j==6 and (l%5==0 or l==29):
                text(x+14,y+39,str(l),'middle',sz=13)
    text(94,705,'Layer','end',sz=13)
    for j,label in enumerate(['Half row','64 per scale','Direct 3 bit']):
        x=110+j*300
        rect(x,729,15,15,colours[j])
        text(x+24,742,f"{label}  ({p['wire']['counts'][j]} matrices)")
    return '\n'.join(svg+['</g></svg>',''])

if __name__=='__main__':
    (R/'frontier.svg').write_text(render())
