from pathlib import Path
import re, json,fitz,subprocess,sys
src = Path(sys.argv[1]) if len(sys.argv)>1 else Path('../paper')
read=lambda name:(src/name).read_text()
def expand(s):
    return re.sub(r'\\input\{([^}]+)\}',lambda m:'\n'+expand(read(m[1].removesuffix('.tex')+'.tex'))+'\n',s)
s=expand(read('paper.tex'))
s=re.sub(r'(?<!\\)%[^\n]*','',s)
aux=read('paper.aux')
labels=dict(re.findall(r'\\newlabel\{(.*?)\}\{\{(.*?)\}',aux))
cites={k:(n,y) for k,y,n in re.findall(r'\\bibcite\{(.*?)\}\{\{\d+\}\{(\d+)\}\{\{(.*?)\}\}',aux)}
def cite(m):
    keys=m[3].replace(' ','').split(',')
    suffix=', '+m[2] if m[2] else ''
    if m[1]=='t':
        return ' and '.join(cites[k][0]+' ('+cites[k][1]+suffix+')' for k in keys)
    return '('+'; '.join(', '.join(cites[k]) for k in keys)+suffix+')'
s=re.sub(r'\\cite([tp])(?:\[([^\]]+)\])?\{([^}]+)\}',cite,s)
s=re.sub(r'\\ref\{([^}]+)\}',lambda m:labels[m[1]],s)
s=re.sub(r'\\label\{[^}]+\}',r'',s)
bbl=read('paper.bbl').split(r'\end{thebibliography}')[0]
refs=[]
for block in re.split(r'\\bibitem\[.*?\]\{[^}]+\}',bbl,flags=re.S)[1:]:
    line=' '.join(block.replace(r'\newblock',' ').replace('pp.\\ ','pp. ').split())
    line=re.sub(r'\\doi\{(.*?)\}',r'doi: \1',line)
    line=re.sub(r'URL \\url\{(https?://([^/]+)/.*?)\}',r'\\href{\1}{\2}',line)
    refs.append(line)
assert len(refs)==len(cites)
bib='\n\n'.join(refs)
Path('bibliography.tex').write_text(bib)
title=re.search(r'\\title\{(.*?)\}',s,re.S)[1].replace('\\\\',' ')
s=title+'\n\nAnonymous authors\n\nAbstract\n\n'+s.split(r'\begin{abstract}')[1].split(r'\end{document}')[0]
s=s.replace(r'\end{abstract}','\n\n')
s=s.split(r'\bibliographystyle')[0]+'\n\n'+r'\section{References}'+'\n\n'+bib+'\n\n'+s.split(r'\appendix')[1]
s=re.sub(r'\\(?:clearpage|newpage|FloatBarrier|pagebreak|noindent|raggedbottom)\b','\n\n',s)
def sec(m):
    global number,appendix,sub,ssub
    if m[2]=='References':
        number=0;appendix=True
        return r'\section{References}'
    if '*' in m[1]:return m[0]
    if m[1]=='section':
        number+=1;sub=ssub=0
    elif m[1]=='subsection':
        sub+=1;ssub=0
    else:ssub+=1
    name=chr(64+number) if appendix else str(number)
    if sub:name+='.'+str(sub)
    if ssub:name+='.'+str(ssub)
    return '\\'+m[1]+'{'+name+'~~~'+m[2]+'}'
number=sub=ssub=0;appendix=False
s=re.sub(r'\\((?:sub)*section\*?)\{([^}]+)\}',sec,s)
s=re.sub(r'\\paragraph\{(.*?)\}\s*',lambda m:'\n\n'+r'\textbf{'+m[1]+'} ',s)
s=re.sub(r'\{\\rm (\w+)\}',r'{\\mathrm{\1}}',s)
s=s.replace(r'\begin{equation}',r'\[').replace(r'\end{equation}',r'\]')
s=re.sub(r'\\\[(.*?)\\\]',lambda m:'\n\n'+m[0]+'\n\n',s,flags=re.S)
s=s.replace(r'\\ \hline','\\\\').replace('c|cc','ccc')
s=re.sub(r'\\\\\[\d+pt\]',lambda m:r'\\',s)
s=s.replace(r'\textstyle','').replace(r'\displaystyle','')
if r'\text{value at the discovery mean}' in s:
    s=s.replace(r'Centring at \(\mu\) leaves',r'The value at the discovery mean is \(\beta+(\mu-c)W\). Centring at \(\mu\) leaves')
s=re.sub(r'\\underbrace\{(.*?)\}_\{\\text\{([^}]+)\}\}',lambda m:m[1] if 'value' not in m[2] else r'\bigl('+m[1]+r'\bigr)',s)
s=s.replace(r'\mathrm{standard\ deviation}',r'\text{standard deviation}')
s=re.sub(r'\\mathrm\{(\w+)\}',lambda m:r'\text{'+m[1]+'}',s)
s=re.sub(r'\\\[\s*\\begin\{array\}\{ccc\}\s*&p&q.*?\\end\{array\}\s*\\\]',lambda m:r"""\begin{center}
\begin{tabular}{lcc}
\hline
Rule & Actual assignment \(p\) & Reference assignment \(q\) \\
\hline
Binary & \(\mathbf{1}\{s>0\}\) & \(T_r(v)\) \\
Fixed, \(r\ge m\) & \(T_m(s)\) & \(T_m(v)\) \\
Fixed, \(r<m\) & \(T_m(s)\) & \(T_r(v)+\dfrac{m-r}{n-r}\bigl(\mathbf{1}-T_r(v)\bigr)\) \\
\hline
\end{tabular}
\end{center}""",s,flags=re.S)
data={'figures':[],'tables':[],'refcount':len(refs)}
def get_arg(txt,command):
    if command not in txt:return ''
    p=txt.index(command)+len(command)
    n=1
    for idx in range(p,len(txt)):
        if txt[idx-1]=='\\':continue
        if txt[idx]=='{':n+=1
        if txt[idx]=='}':n-=1
        if n==0:return txt[p:idx]
    raise ValueError(txt[:100])
def block(m):
    b=m[2]
    caption=get_arg(b,r'\caption{')
    if m[1]=='figure':
        name=re.search(r'\\includegraphics.*?\{figures/(.*?).pdf\}',b)[1]
        assert caption, name
        pdf=fitz.open(src/'figures'/(name+'.pdf'))
        pdf[0].get_pixmap(matrix=fitz.Matrix(2450/pdf[0].rect.width,2450/pdf[0].rect.width),alpha=False).save(name+'.png')
        data['figures'].append(name)
        return '\n\nIMG'+str(len(data['figures']))+'\n\n'+r'\textbf{Figure '+str(len(data['figures']))+'.} '+caption+'\n\n'
    body=re.search(r'\\begin\{tabular\}.*?\\end\{tabular\}',b,re.S)[0]
    body=re.sub(r'\\(cmidrule|addlinespace)(?:\(.*?\)\{.*?\}|\[\d+pt\])?','',body)
    num=str(sum(int(i) for i in data['tables'])+1) if caption else '0'
    assert caption or m[1]=='center',str(b)[:140]
    data['tables'].append(bool(caption))
    p=r'\textbf{Table '+num+'.} '+caption+'\n\n' if caption else ''
    return '\n\n'+p+body+'\n\n'
s=re.sub(r'\\begin\{(figure|table|center)\}(.*?)\\end\{\1\}',block,s,flags=re.S)
Path('structure.json').write_text(json.dumps(data))
Path('combined.tex').write_text(s)
subprocess.run(['pandoc','-f','latex','-t','docx','combined.tex','-o','base.docx'],check=True)
from docx import Document
doc=Document('base.docx')
assert len(doc.tables)==len(data['tables'])
for i,t in enumerate(doc.tables):
 print(i,len(t.rows),len(t.columns),[c.text for c in t.rows[0].cells],[c.text for c in t.rows[1].cells])
for i,p in enumerate(doc.paragraphs):
 print(i,p.style.name,p.text[:66], len(p.text),len(p._p.xpath('.//m:oMath')))
