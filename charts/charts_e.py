"""Dataset figure: (a) network and measurement chain of the field records, (b) one raw record with the recorder's
pre- and post-trigger windows, (c) records per class and subtype. Facts from Xiong et al. (IEEE TSG 2020) and the
dataset files; counts from results/dataset_example.json."""
import os, json
from common import write, RES

D = json.load(open(os.path.join(RES, 'dataset_example.json')))
DEF = {'SIF': 'arc quenched within one cycle', 'MIF': 'arc lasts more than one cycle, then clears',
       'PF': 'not self-clearing: tripped by protection or lasting earth fault', 'TD': 'inrush currents, lightning'}
D['defs'] = [DEF[c] for c in D['classes']]

JS = r"""
const D=DATA_IN;
obsReveal('ch',s=>{
  const T=(x,y,str,o={})=>txt(s,Object.assign({x:x,y:y,'font-size':10,'font-weight':600,fill:LAB},o),str);
  const L=(x1,y1,x2,y2,o={})=>el(s,'line',Object.assign({x1:x1,y1:y1,x2:x2,y2:y2,stroke:TXT,'stroke-width':1.4},o));
  // ───────── (a) network and measurement chain
  T(20,16,'(a) Network and measurement chain',{'font-size':13,'font-weight':800,fill:TXT});
  // HV/MV transformer
  el(s,'circle',{cx:62,cy:118,r:17,fill:'none',stroke:TXT,'stroke-width':1.4});
  el(s,'circle',{cx:62,cy:142,r:17,fill:'none',stroke:TXT,'stroke-width':1.4});
  L(62,72,62,101); T(62,66,'HV supply',{'text-anchor':'middle','font-size':9.5,fill:MUT});
  T(36,124,'HV',{'text-anchor':'end','font-size':9,fill:MUT}); T(36,148,'MV',{'text-anchor':'end','font-size':9,fill:MUT});
  // MV winding to busbar, neutral to the coil
  L(79,142,128,142); L(62,159,62,182);
  // arc-suppression coil (inductor loops) and earth
  let p='M62 182';for(let k=0;k<4;k++)p+=` a7 6 0 1 1 0 12`;el(s,'path',{d:p,fill:'none',stroke:HERO,'stroke-width':1.6});
  L(62,230,62,240);L(50,240,74,240);L(54,245,70,245);L(58,250,66,250);
  T(62,266,'arc-suppression',{'text-anchor':'middle','font-size':9.5,fill:HERO,'font-weight':700}); T(62,278,'(Petersen) coil',{'text-anchor':'middle','font-size':9.5,fill:HERO,'font-weight':700});
  // busbar
  el(s,'rect',{x:126,y:58,width:6,height:170,fill:HERO,rx:1});
  T(129,50,'10 kV busbar',{'text-anchor':'middle','font-size':9.5,fill:MUT});
  // overhead feeders with poles
  const fy=[80,150,205];
  fy.forEach((y,j)=>{const fade=j===2;
    L(132,y,468,y,{stroke:fade?FAINT:TXT,'stroke-dasharray':fade?'4 3':''});
    for(let x=175;x<=455;x+=56){L(x,y-6,x,y+6,{stroke:fade?FAINT:MUT,'stroke-width':1});L(x-5,y-6,x+5,y-6,{stroke:fade?FAINT:MUT,'stroke-width':1})}
  });
  T(468,224,'103 overhead lines, 10 kV, 50 Hz',{'font-size':10,fill:MUT,'text-anchor':'end'});
  // incipient fault on line 1: arc to earth
  const ax=395;el(s,'path',{d:`M${ax} 80 l-6 10 l8 2 l-7 12`,fill:'none',stroke:HERO,'stroke-width':1.8,'stroke-linejoin':'round'});
  L(ax-10,106,ax+6,106,{'stroke-width':1.2});L(ax-6,110,ax+2,110,{'stroke-width':1.2});
  T(ax+12,104,'arc',{'font-size':9.5,fill:HERO,'font-weight':700});
  // sensors on line 2: Rogowski coil (ring) and capacitive divider, wired to the recorder
  const rx=215,ry=150;
  el(s,'ellipse',{cx:rx,cy:ry,rx:6,ry:13,fill:'none',stroke:DATA,'stroke-width':2.2});
  const cx=285;L(cx,ry,cx,ry+14,{stroke:DATA,'stroke-width':1.4});L(cx-9,ry+14,cx+9,ry+14,{stroke:DATA,'stroke-width':2});
  L(cx-9,ry+19,cx+9,ry+19,{stroke:DATA,'stroke-width':2});L(cx,ry+19,cx,ry+30,{stroke:DATA,'stroke-width':1.4});
  T(rx,ry-31,'PCB Rogowski coils',{'text-anchor':'middle','font-size':9,fill:DATA,'font-weight':700});
  T(rx,ry-20,'Ia, Ib, Ic, In',{'text-anchor':'middle','font-size':9,fill:DATA});
  T(cx+14,ry+16,'space capacitive dividers',{'font-size':9,fill:DATA,'font-weight':700});
  T(cx+14,ry+27,'Va, Vb, Vc',{'font-size':9,fill:DATA});
  // recorder box
  el(s,'rect',{x:150,y:238,width:206,height:40,rx:5,fill:FAINTDATA,stroke:DATA,'stroke-width':1.2});
  T(253,254,'Fault recording device',{'text-anchor':'middle','font-size':10.5,fill:HERO,'font-weight':800});
  T(253,268,'triggered by abnormal voltages or currents',{'text-anchor':'middle','font-size':9,fill:LAB});
  L(rx,ry+13,rx,238,{stroke:DATA,'stroke-width':1,'stroke-dasharray':'3 2'});
  L(cx,ry+30,cx,238,{stroke:DATA,'stroke-width':1,'stroke-dasharray':'3 2'});
  T(150,300,'Recorded in July 2016',{'font-size':9.5,fill:MUT});

  // ───────── (c) classes and subtypes
  const C0=505,C1=852;
  T(C0,16,'(c) Labelled records: 236 events, 4 classes, 12 subtypes',{'font-size':13,'font-weight':800,fill:TXT});
  const nmax=Math.max(...D.n_class),bx0=C0+40,bx1=C1-34,bw=n=>n/nmax*(bx1-bx0);
  const shades=[HERO,DATA,DATA2,FAINTDATA,'#D0E3FF','#E8F0FC'];
  D.classes.forEach((c,k)=>{const y=52+k*62;
    T(C0,y+12,c,{'font-size':13,'font-weight':800,fill:TXT});
    let x=bx0;const subs=D.subtypes.filter(q=>q.cls===k);
    subs.forEach((q,j)=>{const w=bw(q.n);
      el(s,'rect',{x:x,y:y,width:Math.max(w-1.5,1),height:18,rx:2,fill:shades[j]});
      if(w>18)T(x+w/2,y+12.5,q.n,{'text-anchor':'middle','font-size':9.5,'font-weight':700,fill:j<2?'#FFFFFF':HERO});
      else T(x+w/2,y-3.5,q.n,{'text-anchor':'middle','font-size':8.5,'font-weight':700,fill:HERO});   // narrow segment: count above the bar
      x+=w});
    T(x+6,y+13,D.n_class[k],{'font-size':12,'font-weight':800,fill:TXT});
    T(bx0,y+32,D.defs[k],{'font-size':9.5,fill:LAB});
    T(bx0,y+44,subs.length+' subtypes ('+subs.map(q=>q.s).join(', ')+')',{'font-size':9,fill:MUT});
  });
  T(C0,300,'Labels from waveform analysis and field identification',{'font-size':9.5,fill:MUT});

  // ───────── (b) one record and the recording window
  const Y0=330,X0=96,X1=852,tmax=320,tx=t=>X0+t/tmax*(X1-X0),Tc=20;
  T(20,Y0,'(b) One raw record (SIF record '+(D.idx+1)+'): four pre-trigger and twelve post-trigger cycles at 4096 Hz',{'font-size':13,'font-weight':800,fill:TXT});
  const strip=(y0,h,arr,cols,lab,unit)=>{const mx=Math.max(...arr.flat().map(Math.abs))*1.05,yy=v=>y0+h/2-v/mx*h/2;
    el(s,'rect',{x:tx(0),y:y0,width:tx(80)-tx(0),height:h,fill:TRACK});
    L(tx(0),y0+h/2,tx(320),y0+h/2,{stroke:GRID,'stroke-width':.8});
    cols.forEach((c,ch)=>el(s,'path',{d:'M'+arr.map((r,n)=>`${tx(n*2/D.fs*1000).toFixed(1)} ${yy(r[ch]).toFixed(1)}`).join(' L '),
      fill:'none',stroke:c,'stroke-width':ch===3?1:1.15,'stroke-dasharray':ch===3?'2 2':''}));
    T(X0-10,y0+h/2-2,lab,{'text-anchor':'end','font-size':10.5,'font-weight':700,fill:TXT});
    T(X0-10,y0+h/2+11,unit,{'text-anchor':'end','font-size':9,fill:MUT});
  };
  strip(Y0+18,78,D.I,[HERO,DATA,DATA2,FAINT],'Ia, Ib, Ic, In','current (A)');
  strip(Y0+104,64,D.V,[HERO,DATA,DATA2],'Va, Vb, Vc','voltage (V)');
  const ya=Y0+176;
  L(tx(0),ya,tx(320),ya,{stroke:GRID,'stroke-width':1});
  for(let k=0;k<=16;k++){const x=tx(k*Tc);L(x,ya,x,ya+(k%4===0?7:4),{stroke:FLOOR,'stroke-width':1})}
  [0,80,160,240,320].forEach(t=>T(tx(t),ya+18,t+(t===320?' ms':''),{'text-anchor':'middle','font-size':9.5,fill:MUT}));
  L(tx(80),Y0+14,tx(80),ya,{stroke:HERO,'stroke-width':1.3,'stroke-dasharray':'4 3'});
  T(tx(80)+4,Y0+14,'trigger',{'font-size':9.5,'font-weight':700,fill:HERO});
  const by=ya+28;
  el(s,'rect',{x:tx(0),y:by,width:tx(80)-tx(0)-2,height:16,rx:3,fill:DATA2});
  el(s,'rect',{x:tx(80)+2,y:by,width:tx(320)-tx(80)-2,height:16,rx:3,fill:DATA});
  T((tx(0)+tx(80))/2,by+11.5,'4 cycles · 80 ms · 328 samples',{'text-anchor':'middle','font-size':9.5,'font-weight':700,fill:'#FFFFFF'});
  T((tx(80)+tx(320))/2,by+11.5,'12 cycles · 240 ms · 984 samples',{'text-anchor':'middle','font-size':9.5,'font-weight':700,fill:'#FFFFFF'});
  T(X0-10,by+12,'recorder window',{'text-anchor':'end','font-size':10,'font-weight':700,fill:TXT});
  T(tx(0),by+34,'N = 1312 samples per channel · 320 ms · 81.92 samples per 50 Hz cycle · 7 channels (Ia, Ib, Ic, In, Va, Vb, Vc)',{'font-size':10,fill:LAB});
});
"""
write('fig_dataset', title='Dataset', h2='Field records: overhead lines of a resonant-earthed 10 kV network',
      sub='', src='', vw=870, vh=580, js=JS, data=D)
print('ok')
