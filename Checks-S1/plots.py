"""Vector figures for supplementary information. Run after the two checks."""
from reportlab.pdfgen.canvas import Canvas
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pathlib import Path
import math, sys, csv, json
fontdir=Path(reportlab.__file__).parent/'fonts'
for family,fn in [('Vera','Vera.ttf'),('VeraBold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(family,str(fontdir/fn)))
res=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
ink='#1f3040'; teal='#006f68'; bronze='#b44919'; grey='#516778'; line='#cfdae0'
def stroke(color,width=1,ds=()):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.setDash(list(ds))
def fill(color): c.setFillColor(HexColor(color))
def text(x,y,t,s=10,col=ink,align='ctr',font='Helvetica'):
    c.setFont('VeraBold' if font=='Helvetica-Bold' else 'Vera',s*.95);fill(col)
    {'left':c.drawString,'right':c.drawRightString,'ctr':c.drawCentredString}[align](x,y,t)
def begin(file,title,h):
    pdf=Canvas(str(out/(file+'.pdf')),pagesize=(460,h),invariant=1,initialFontName='Vera')
    pdf.setAuthor("Gyuyoung Park");pdf.setTitle(title)
    return pdf
def segment(x1,y1,x2,y2,color=line,width=.65,ds=()):
    stroke(color,width,ds);c.line(x1,y1,x2,y2)
def end():
    c.showPage();c.save()
def marker(x,y,n,col):
    stroke(col,1.1);fill('#ffffff')
    if n==0:c.circle(x,y,3,fill=1);return
    if n==1:c.rect(x-2.7,y-2.7,5.4,5.4,fill=1);return
    path=c.beginPath();path.moveTo(x,y+3.7);path.lineTo(x+3.4,y-2.6 if n==2 else y)
    if n==3:path.lineTo(x,y-3.7)
    path.lineTo(x-3.4,y-2.6 if n==2 else y);path.close();c.drawPath(path,fill=1)
tests=json.loads((res/'transfer.json').read_text('utf8'))['tests']
c=begin('figS1-cell-averages','A scalar field on one magnetic element',152)
for i,rec in enumerate(tests):
    x0=32+231*i;w=188;Y=lambda v:67+52*v
    n=2 if i==0 else 4
    text(x0-18,137,'(a)' if not i else '(b)',11,align='left',font='Helvetica-Bold')
    text(x0+w/2,137,'Dipole spacing '+str(rec['a_nm'])+' nm',11,font='Helvetica-Bold')
    for j in range(n):
        fill('#ecf3f6' if j%2==0 else '#f9fbfc')
        c.rect(x0+w*j/n,Y(-.55),w/n,Y(1.05)-Y(-.55),fill=1,stroke=0)
    for j in range(n+1):
        xx=x0+w*j/n;segment(xx,Y(-.55),xx,Y(1.05),line,.7);text(xx,25,('%g'%(j/n)),9)
    for t in (-.5,0,.5,1):
        text(x0-6,Y(t)-3,'%g'%t,9,align='right')
        segment(x0,Y(t),x0+w,Y(t),grey if t==0 else line,.6)
    path=c.beginPath();path.moveTo(x0,Y(1));path.curveTo(x0+w/3,Y(-1),x0+2*w/3,Y(-1),x0+w,Y(1))
    stroke(teal,1.9);c.drawPath(path)
    from fractions import Fraction
    for j,val in enumerate(rec['exact_pattern']):
        y=Y(float(Fraction(val)))
        segment(x0+w*j/n+1,y,x0+w*(j+1)/n-1,y,bronze,2.4)
    text(x0+w/2,8,'Local coordinate r',10)
end()
rows=list(csv.DictReader(open(res/'probes.csv',encoding='utf8')))
c=begin('figS2-increments','Reverse transmission under dipole refinement',185)
cols=['#864285','#38669c','#00766c','#23343c']
for i,(key,title,base,lim) in enumerate([('wave_fraction','Waveform RMS (%)',0.02,0.2),('phase_deg','Phase RMS (deg)',0.01,0.1)]):
    x0=38+232*i
    y=lambda v:49+25.5*math.log2(v/base)
    X=lambda a:x0+14+117*math.log2(a/.25)
    text(x0-28,169,'(a)' if not i else '(b)',11,align='left',font='Helvetica-Bold')
    text(x0+73,169,title,11,font='Helvetica-Bold')
    for j in range(5):
        t=base*2**j
        text(x0-6,y(t)-3,'%.2f'%t,9,align='right')
        segment(x0,y(t),x0+145,y(t))
    for a in (.25,.5):
        segment(X(a),y(base),X(a),y(16*base)+5)
        text(X(a),36,'%g'%a,9)
    text(x0+73,21,'Coarser dipole spacing (nm)',10)
    segment(x0,y(lim),x0+145,y(lim),bronze,1.05,[4,2])
    text(x0+148,y(lim)-3,'limit',9,bronze,'left')
    for j,d in enumerate([12,24,48,56]):
        pts=[]
        for r,a in [(6,.25),(4,.5)]:
            row=next(v for v in rows if int(v['row'])==r and int(v['x_nm'])==-d)
            val=float(row[key])*(1 if i else 100)
            pts.append((X(a),y(val)))
        segment(*pts[0],*pts[1],cols[j],1.2)
        for x,v in pts: marker(x,v,j,cols[j])
text(146,4,'Distance downstream',9.5,align='right')
for j,d in enumerate([12,24,48,56]):
    marker(161+54*j,7,j,cols[j]);text(169+54*j,4,str(d)+' nm',9,align='left')
end()
