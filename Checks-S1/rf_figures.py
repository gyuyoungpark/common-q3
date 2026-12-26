"""Draw Figs. 5 and S3 solely from Dataset S1. No solver or trajectory."""
import sys,zipfile,json,io
from pathlib import Path
import numpy as np
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as color
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
for f in ('Vera','VeraBd'):
    pdfmetrics.registerFont(TTFont(f,str(Path(reportlab.__file__).parent/'fonts'/(f+'.ttf'))))
ink='#1f3040'
grey='#52697a'
teal='#006f68'
rust='#b44919'
grid='#d2dce2'
def start(n,h,title):
    global doc
    assert not (out/n).exists()
    doc=Canvas(str(out/n),pagesize=(472,h),invariant=1,initialFontName='Vera')
    doc.setTitle(title)
    doc.setAuthor('Gyuyoung Park')
def line(x,y,X,Y,col=grid,w=.65,dash=()):
    doc.setStrokeColor(color(col));doc.setLineWidth(w);doc.setDash(list(dash));doc.line(x,y,X,Y)
def rect(x,y,w,h,col,stroke=None):
    doc.setFillColor(color(col))
    if stroke:
        doc.setLineWidth(.28);doc.setStrokeColor(color(stroke));doc.setDash([])
    doc.rect(x,y,w,h,fill=1,stroke=int(stroke is not None))
def txt(x,y,v,size=9.6,col=ink,side='left',bold=False):
    doc.setFont('VeraBd' if bold else 'Vera',size)
    doc.setFillColor(color(col))
    {'left':doc.drawString,'right':doc.drawRightString,'mid':doc.drawCentredString}[side](x,y,str(v))
def curve(x,y,col,w=1,dash=()):
    doc.setLineWidth(w);doc.setStrokeColor(color(col));doc.setDash(list(dash))
    path=doc.beginPath()
    path.moveTo(x[0],y[0])
    for a,b in zip(x[1:],y[1:]):path.lineTo(a,b)
    doc.drawPath(path)
with zipfile.ZipFile(sys.argv[1]) as data:
    def read(n):return data.read('RF1/'+n)
    plan=json.loads(read('plan.json'))
    result=json.loads(read('analysis.json'))
    prof=np.load(io.BytesIO(read('profiles.npz')),allow_pickle=False)
    start('fig5-local-response.pdf',211,'Local drive and susceptibility under magnetic mesh refinement')
    txt(1,198,'(a)  Drive and element layout',10.7,bold=True)
    txt(278,198,'(b)  Response difference (%)',10.7,bold=True)
    x=prof['x_nm'][::4]
    d=plan['drive']
    u=x-d['x0_nm']
    g=np.exp(-0.5*(u/d['sigma_nm'])**2)*np.cos(2*np.pi*u/d['lambda_nm'])
    txt(1,169,'Drive',9,grey)
    scale=1.54
    pos=61+64*scale
    line(61,172,61+128*scale,172)
    curve(pos+scale*x,172+13*g,ink,1.1)
    for k in [-64,-24,0,24,64]:txt(pos+scale*k,149,k,8.6,grey,'mid')
    txt(4,149,'x (nm)',8.8,grey)
    X=279
    pitch=27
    for t in (0,2,4,6):
        at=X+t*pitch
        line(at,25,at,143,rust if t==2 else grid,.85 if t==2 else .55,(3,2) if t==2 else ())
        txt(at,149,t,9,rust if t==2 else grey,'mid')
    txt(X+2*pitch,168,'2% limit',9,rust,'mid')
    line(X+2*pitch,164,X+2*pitch,160,rust)
    for j,(k,title,col) in enumerate([('H4','H4',rust),('mixed','Centered',teal),('shift','Shifted',rust),('H2','H2',ink)]):
        y=129-j*30
        txt(1,y-3,title,9.4,ink,bold=(j==1))
        index=plan['order'].index(k)+1
        with np.load(io.BytesIO(read(f'runs/{index:02}-{k}/field.npz')),allow_pickle=False) as r:
            for x0,x1,y0,y1 in r['trace_bounds_nm']:
                isfine=x1-x0<3
                rect(pos+scale*x0,y+scale*y0,scale*(x1-x0),scale*(y1-y0),'#b5e2db' if isfine else '#edf1f4',teal if isfine else '#8195a4')
        C=result['cost']
        chi=lambda k:complex(C[k]['chi_real_invT'],C[k]['chi_imag_invT'])
        err=100*abs(chi(k)/chi('H1a')-1)
        if k!='H2':assert abs(err-result['candidates']['H1a'][k]['wave_pct'])<1e-12
        rect(X,y-5,err*pitch,10,col)
        txt(X+err*pitch+4,y-3.1,f'{err:.3f}',9.1,col)
    for xl,t,co,b in [(61,'4 nm','#edf1f4','#8195a4'),(131,'2 nm','#b5e2db',teal)]:
        rect(xl,6,11,7,co,b)
        txt(xl+15,6,t,9,grey)
    txt(278,6,'Reference  h = 1 nm, a = 0.125 nm',9,grey)
    doc.showPage();doc.save()
    start('figS3-local-profile.pdf',173,'Local transverse response across the drive')
    xx=prof['x_nm']
    mask=abs(xx)<=12
    for j,(xlim,lim,title) in enumerate([(30,3,'(a)  In-phase response'),(273,.6,'(b)  Difference from reference')]):
        txt(xlim-24,161,title,10.4,bold=True)
        X=xlim+96+8*xx[mask]
        for y in (-lim,0,lim):
            yp=97+49*y/lim
            txt(xlim-5,yp-3,f'{y:g}',8.6,grey,'right')
            line(xlim,yp,xlim+192,yp,grid,.6)
        for t in (-12,-6,0,6,12):txt(xlim+96+8*t,35,t,8.7,grey,'mid')
        txt(xlim+96,21,'x (nm)',9,ink,'mid')
        for k,col in [('H1a',ink),('H4',rust),('mixed',teal)]:
            if j and k=='H1a':continue
            v=(prof[k][mask]-j*prof['H1a'][mask]).real*1.e6
            assert np.max(abs(v))<lim
            curve(X,97+49*v/lim,col,1.7 if k=='H1a' else 1.15,(3,1.8) if k=='mixed' else ())
    for xl,label,col in [(74,'Fine reference',ink),(189,'H4',rust),(251,'Centered patch',teal)]:
        line(xl,7,xl+19,7,col,1.5,(3,1.8) if col==teal else ())
        txt(xl+24,4,label,9,ink)
    doc.showPage();doc.save()
