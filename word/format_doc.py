from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as A,WD_LINE_SPACING as LS, WD_TAB_ALIGNMENT as TA
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import re,json,os
from copy import deepcopy
d=Document('base.docx')
data=json.loads(Path('structure.json').read_text())
s=d.sections[0]
s.page_width=Inches(8.5);s.page_height=Inches(11)
s.left_margin=s.right_margin=Inches(.89)
s.top_margin=Inches(.89);s.bottom_margin=Inches(.87)
s.header_distance=Inches(.47);s.footer_distance=Inches(.45)
serif='Times New Roman';sans='Arial'
sz=11
black=RGBColor.from_string("000000")
def el(tag,**attrs):
 a=OxmlElement(tag)
 for k,v in attrs.items():a.set(qn('w:'+k),str(v))
 return a
def clean(node,suffix):
 for n in list(node):
  if n.tag in [qn('w:'+t) for t in suffix]:node.remove(n)
def make(name,font,size,bold=False,before=0,after=0,align=A.LEFT,spacing=1.0,keep=False):
 st=d.styles[name] if name in d.styles else d.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
 if name!='Normal':st.base_style=d.styles['Normal']
 pr=st.element.get_or_add_pPr()
 clean(pr,['spacing','ind','pBdr','contextualSpacing','tabs','jc','keepNext','keepLines','pageBreakBefore'])
 clean(st.element.get_or_add_rPr(),['rFonts','color','sz','i','b','caps','smallCaps','u','spacing'])
 st.font.name=font;st.font.size=Pt(size);st.font.color.rgb=black;st.font.italic=False;st.font.bold=bold
 pf=st.paragraph_format;pf.space_before=Pt(before);pf.space_after=Pt(after)
 pf.first_line_indent=Pt(0);pf.left_indent=Pt(0);pf.right_indent=Pt(0);pf.keep_with_next=keep;pf.keep_together=keep
 pf.alignment=align;pf.line_spacing=spacing;pf.widow_control=True
 return st
make('Normal',serif,sz,after=5,align=A.JUSTIFY,spacing=1.0)
make('Title',sans,17,True,0,10,keep=True)
make('Author',serif,11.5,True,0,9,keep=True)
make('Abstract Title',sans,11,True,3,5,A.CENTER,keep=True)
ab=make('Abstract',serif,10.5,False,0,8,A.JUSTIFY,1.015)
ab.paragraph_format.left_indent=ab.paragraph_format.right_indent=Inches(.25)
make('Heading 1',sans,13,True,9,6,keep=True)
make('Heading 2',sans,11.5,True,8,5,keep=True)
make('Caption',serif,10,False,1,6,A.JUSTIFY)
make('Figure',serif,10,False,3,2,A.CENTER,keep=True)
make('Tabular',serif,10,False,0,0,A.CENTER)
make('Display Equation',serif,11,False,3,6,A.CENTER,keep=True)
ref=make('Bibliography',serif,10.5,False,0,5,A.LEFT,1.0)
ref.paragraph_format.first_line_indent=Inches(-.18);ref.paragraph_format.left_indent=Inches(.18);ref.paragraph_format.keep_together=True
for sty,typ,size,col in [('Hyperlink',serif,10,'174E70'),('Verbatim Char','Courier New',9.5,'171717')]:
 st=d.styles[sty];clean(st.element.get_or_add_rPr(),['rFonts','color','sz','u','shd'])
 st.font.name=typ;st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string(col);st.font.underline=False
head=s.header.paragraphs[0]
head.style=make('Running Header',serif,9.5,False,0,0)
head.add_run('Research manuscript')
head.paragraph_format.tab_stops.add_tab_stop(Inches(6.72),TA.RIGHT)
head.add_run('\tMirages in the Machine').italic=True
p=s.footer.paragraphs[0];p.style=make('Page Number',serif,10,False,0,0,A.CENTER)
p._p.append(el('w:fldSimple',instr='PAGE'))
def set_math(p,size):
 for mr in p._p.xpath('.//m:r'):
  prop=mr.find(qn('w:rPr'))
  if prop is None:
    prop=el('w:rPr')
    mr.insert(1 if mr.find(qn('m:rPr')) is not None else 0,prop)
  clean(prop,['rFonts','sz'])
  prop.append(el('w:rFonts',ascii='Cambria Math',hAnsi='Cambria Math'))
  prop.append(el('w:sz',val=round(2*size)))
for t,table in enumerate(d.tables):
 rows=table.rows
 n=len(table.columns)
 line=table.cell(0,0).text
 headers=2 if not line and table.cell(0,0)._tc.grid_span==1 else 1
 if n==6 and line=='Bank' and len(rows)==9:
  w=[1.11,1.22,1.02,1.02,1.02,1.06]
  for a,b in [(1,4),(5,8)]:table.cell(a,0).merge(table.cell(b,0))
 elif n==8 and headers==2:
  w=[.85,1.15,.62,.62,.61,1.00,1.00,.73]
  for a,b in [(2,5),(6,7)]:table.cell(a,0).merge(table.cell(b,0))
 elif n==11 and len(rows)==26:
  w=[.82,.57,.53,.525,.525,.525,.525,.69,.70,.60,.54]
  for j in [2,10,18]:table.cell(j,0).merge(table.cell(j+7,0))
  for j in [2,6,10,14,18,22]:table.cell(j,1).merge(table.cell(j+3,1))
 elif n==5 and headers==2:w=[1.29,1.4,1.23,1.4,1.23]
 elif line=="Arm":w=[1.43,1.32,3.8]
 elif line=='Rule':w=[1.45,1.99,3.11]
 elif line=='Panel' and table.cell(0,1).text=='Mirror':w=[1.2,1.87,.95,1.25,1.1]
 else:
  w=[1.48]+[(6.55-1.48)/(n-1)]*(n-1)
 assert len(w)==n,(w,n)
 table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
 tpr=table._tbl.tblPr
 tpr.find(qn('w:tblW')).set(qn('w:type'),'dxa');tpr.find(qn('w:tblW')).set(qn('w:w'),str(round(sum(w)*1440)))
 clean(tpr,['tblBorders','tblCellMar'])
 borders=el('w:tblBorders')
 for edge in ['top','bottom','left','right','insideH','insideV']:
  borders.append(el('w:'+edge,val='single',sz='4',color='D9D9D9'))
 tpr.append(borders)
 padding=el('w:tblCellMar')
 for edge in ['top','bottom','left','right']:padding.append(el('w:'+edge,w=((23 if n==11 or (n==5 and headers==2) else 34) if edge in ['top','bottom'] else 64),type='dxa'))
 tpr.append(padding)
 for j,col in enumerate(table.columns):col.width=Inches(w[j])
 if headers==2:
  for j in range(n):
   if table.cell(0,j).text or table.cell(0,j)._tc.grid_span>1:break
   table.cell(0,j).text=table.cell(1,j).text;table.cell(1,j).text=''
   table.cell(0,j).merge(table.cell(1,j))
 grid=[row.cells for row in table.rows]
 for r,row in enumerate(table.rows):
  trPr=row._tr.get_or_add_trPr();trPr.append(el('w:cantSplit'))
  if r<headers and trPr.find(qn('w:tblHeader')) is None:trPr.append(el('w:tblHeader'))
  for j,cell in enumerate(row.cells):
   if r and grid[r-1][j]._tc is grid[r][j]._tc:continue
   if j and grid[r][j-1]._tc is cell._tc:continue
   cell.width=Inches(sum(w[j:j+cell._tc.grid_span]));cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   h=r<headers
   tc=cell._tc;tcpr=tc.get_or_add_tcPr();tcpr.append(el('w:shd',fill=('E6EDF2' if h else 'FFFFFF')))
   cp=cell.paragraphs[0]
   for extra in cell.paragraphs[1:]:
    if not extra.text and not extra._p.xpath(".//m:oMath"):extra._p.getparent().remove(extra._p)
   cp.style='Tabular';pf=cp.paragraph_format;pf.keep_with_next=r<len(rows)-1;pf.keep_together=True
   cp.alignment=A.LEFT if j==0 or (n==8 and j==1) or (line=='Arm' and j==2) or (line=='Panel' and j==1) else A.CENTER
   for rr in cp.runs:
    rr.bold=h
    if rr.style.name!='Verbatim Char':rr.font.name=serif;rr.font.size=Pt(10 if n<9 else 9.5)
   set_math(cp,10 if n<9 else 9.5)
ps=d.paragraphs
for i,p in enumerate(ps):
 if p.style.name=='Heading 1' and p.text.endswith('Results') and ps[i-2].text=='IMG'+str(data['figures'].index('effects')+1):
  ps[i-2]._p.addprevious(p._p)
  ps[i-2]._p.addprevious(ps[i+1]._p)
ps=d.paragraphs
for i,p in enumerate(ps):
 if p.text.startswith('Table 1.') and ps[i+1].text.startswith('The primary difference'):
  if ps[i-2].text.startswith('IMG') and p._p.getnext().tag==qn('w:tbl'):
   tab=p._p.getnext()
   ps[i-2]._p.addprevious(p._p)
   ps[i-2]._p.addprevious(tab)
   ps[i-2]._p.addprevious(ps[i+1]._p)
ps=d.paragraphs
for i,p in enumerate(ps):
 if p.style.name=='Heading 2' and p.text.startswith('6.2') and ps[i-2].text.startswith('IMG'):
  for para in ps[i:i+3]:ps[i-2]._p.addprevious(para._p)
ps=d.paragraphs
ref0=next(i for i,p in enumerate(ps) if p.text=="References")
app0=ref0+1+data['refcount']
assert ps[app0].style.name=='Heading 1',ps[app0].text
for i,p in enumerate(ps):
 t=p.text
 pf=p.paragraph_format
 if i<4:p.style=['Title','Author','Abstract Title','Abstract'][i]
 elif ref0<i<app0:p.style='Bibliography'
 elif t.startswith('IMG'):
  j=int(t[3:]);p.clear();p.style='Figure'
  pic=p.add_run().add_picture(data['figures'][j-1]+'.png',width=Inches(6.05 if data['figures'][j-1]=='effects' else 5.91 if data['figures'][j-1]=='parts' else 6.6))
  alts={
   'freeze':'In rotated controls, average precision rises for a fresh search and falls for the previous winner in all 24 dataset, token and block combinations. The fitted encoders show both gains and losses. Each comparison uses the same starting score.',
   'effects':'Dots compare checkpoint and discovery centring across three datasets, four blocks and two token types. In every combination, fixed retrieval improves on average under checkpoint centring. Scores with a strict firing limit fall for three combinations.',
   'example':'Two targets rank first and third in raw scores. At centre A both assignments score 9/19. At centre B the raw reference takes ranks 1 and 2, scoring 4/9, and the gate takes ranks 1 and 3, scoring 1.',
   'parts':'For rotated controls, changing the winning unit adds 4.03 points to the average fixed retrieval score on a 100-point scale. Changing the firing count adds 5.13 points. The change in the gap between gated and raw retrieval subtracts 0.04 points on average.'}
  pic._inline.docPr.set('descr',alts.get(data['figures'][j-1],ps[i+1].text))
 elif re.match(r'^(Table|Figure) \d+\.',t):
  p.style='Caption';pf.keep_together=True;pf.keep_with_next=t.startswith('Table')
  if t.startswith('Table'):pf.space_after=Pt(4);pf.space_before=Pt(4)
 elif p._p.xpath('.//m:oMathPara'):
  p.style='Display Equation';ps[i-1].paragraph_format.keep_with_next=True
  pf.keep_with_next=not ps[i+1].style.name.startswith('Heading')
 elif p.style.name=='Source Code':
  p.style='Normal';pf.keep_together=True;pf.alignment=A.LEFT;ps[i-1].paragraph_format.keep_with_next=True
 elif not p.style.name.startswith('Heading'):p.style='Normal'
 if i in (ref0,app0) or p.text.endswith('Score identities and controls'):pf.page_break_before=True
 if i>=app0 and p.style.name=='Normal':pf.space_after=Pt(3)
 if i>=app0 and i>=len(ps)-11:
  if p.style.name.startswith('Heading'):pf.space_before=Pt(3);pf.space_after=Pt(4)
  else:pf.space_after=Pt(2)
 if p.text.startswith(('Searches share images','The primary difference','Native banks scored','For strict')):pf.keep_together=True
 if p._p.getprevious() is not None and p._p.getprevious().tag==qn('w:tbl'):pf.space_before=Pt(7)
 set_math(p,10 if p.style.name=='Caption' else 11)
d.core_properties.title=ps[0].text
d.core_properties.author="Anonymous authors"
d.core_properties.subject="Vision sparse autoencoder evaluation"
d.core_properties.last_modified_by='Anonymous authors'
d.core_properties.comments=''
d.save('Mirages-centering-v2.docx')
