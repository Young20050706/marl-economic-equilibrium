"""Shared monochrome XeLaTeX writer. Each output .tex is self contained."""
import csv,io,subprocess,shutil,os,sys,math,re,hashlib
from .game import *
DEST=ROOT/'papers'
DEST.mkdir(exist_ok=True)
ALGS=['Q-learning','Dyna-Q','REINFORCE','MAPPO']
AN=dict(zip(ALG,ALGS))
def fmt(x,n=4,sign=False):
    if x is None or x=='':return '---'
    x=float(x)
    if abs(x)<.5*10**(-n):x=0.
    return '$'+format(x,('+' if sign else '')+'.'+str(n)+'f')+'$'
def pc(x,n=1):
    if x is None or x=='':return '---'
    return fmt(100*float(x),n)[:-1]+r'\%$'
def ci(lo,hi,n=3,scale=1):
    return '$['+format(float(lo)*scale,'.'+str(n)+'f')+r',\, '+format(float(hi)*scale,'.'+str(n)+'f')+']$'
def wilson(a,n):
    z=1.95996398454;p=a/n
    m=(p+z*z/(2*n))/(1+z*z/n)
    d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,m-d),min(1,m+d)
def boot(y,key='',sample=10000):
    if len(y)==0:return None,None
    y=np.array(y,float)
    rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12],16))
    return tuple(np.quantile(y[rng.integers(0,len(y),(sample,len(y)))].mean(1),[.025,.975]))
def head(title,subtitle,short):
    return r"""% !TeX program = xelatex
% UTF-8. All data and drawings are included below. Compile twice.
\documentclass[UTF8,a4paper,12pt,fontset=fandol]{ctexart}
\usepackage[margin=25mm,top=24mm,bottom=24mm,footskip=12mm,headheight=15pt,headsep=7mm]{geometry}
\usepackage{fontspec,amsmath,amssymb,booktabs,array,graphicx,tikz,fancyhdr,setspace,caption}
\usepackage[unicode,hidelinks]{hyperref}
\setmainfont{TeX Gyre Termes}
\IfFontExistsTF{SimSun}{\setCJKmainfont{SimSun}[BoldFont=SimHei]}{}
\IfFontExistsTF{SimHei}{\setCJKsansfont{SimHei}}{}
\hypersetup{pdftitle={"""+title+r"""},pdfsubject={双厂商定价实验}}
\setstretch{1.30}
\setlength{\parindent}{2em}
\setlength{\parskip}{.26em}
\setlength{\emergencystretch}{2em}
\setlength{\abovedisplayskip}{6pt}\setlength{\belowdisplayskip}{6pt}
\renewcommand{\arraystretch}{1.12}
\setlength{\tabcolsep}{4.5pt}
\raggedbottom
\ctexset{section={format=\large\bfseries,number=\arabic{section},beforeskip=1ex,afterskip=.6ex},
subsection={format=\normalsize\bfseries,beforeskip=1.1ex,afterskip=.45ex,number=\thesection.\arabic{subsection}}}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small """+short+r"""}\fancyhead[R]{\small 强化学习课程项目}
\fancyfoot[C]{\thepage}\renewcommand{\headrulewidth}{.3pt}
\captionsetup{font=small,labelfont=bf,labelsep=quad,skip=4pt}
\captionsetup[table]{position=above}
\newcommand{\tnote}[1]{\par\vspace{1pt}\noindent\begin{minipage}{\linewidth}\setstretch{1.16}\footnotesize #1\end{minipage}\par}
\newcommand{\lead}[1]{\par\noindent\textbf{#1}\enspace}
\newcommand{\page}[1]{\clearpage\section{#1}}
\begin{document}
\thispagestyle{plain}
\begin{center}
{\LARGE\bfseries """+title+r"""}\par\vspace{4pt}
{\normalsize """+subtitle+r""" \quad 2026 年 12 月 12 日}
\end{center}
"""
def table(title,headers,rows,note='',spec=None,size='small',gap='4pt'):
    if spec is None:spec='l'+'r'*(len(headers)-1)
    ss=[r'\par\medskip\noindent\begin{minipage}{\linewidth}\centering',
        r'\captionof{table}{'+title+'}',r'\setstretch{1.13}\setlength{\tabcolsep}{'+gap+'}\\'+size,
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+r'@{}}\toprule',
        ' & '.join(headers)+r'\\ \midrule']
    for r in rows:
        if isinstance(r,str):ss.append(r);continue
        assert len(r)==len(headers),(title,r)
        ss.append(' & '.join(map(str,r))+r'\\')
    ss.append(r'\bottomrule\end{tabular*}')
    if note:ss.append(r'\par\raggedright\tnote{注：'+note+'}')
    ss.append(r'\end{minipage}\par\medskip')
    return '\n'.join(ss)+'\n'
def forest(title,ax,rows,ticks,ref=0,scale=1,digits=2):
    left,right=ticks[0],ticks[-1];axis=lambda x:2.67+9.5*(x-left)/(right-left)
    height=.65*len(rows)
    tex=[r'\par\medskip\noindent\begin{minipage}{\linewidth}\centering\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]']
    for t in ticks:
        x=axis(t);style='black,densely dashed' if t==ref else 'black!20'
        tex.append(fr'\draw[{style}] ({x:.3f},0)--({x:.3f},{height}) ;\node[below] at ({x:.3f},0) {{{t:g}}};')
    for j,(name,m,l,h) in enumerate(rows):
        y=height-.33-j*.65
        assert left-1e-6<=l*scale<=h*scale<=right+1e-6,(name,l,h)
        a,b,c=[axis(x*scale) for x in (l,h,m)]
        tex.append(fr'\node[anchor=east] at (2.52,{y}) {{{name}}};\draw[line width=.65pt] ({a:.4f},{y})--({b:.4f},{y});')
        for x in (a,b):tex.append(fr'\draw ({x:.4f},{y-.075})--({x:.4f},{y+.075});')
        tex.append(fr'\fill ({c:.4f},{y}) circle (1.65pt);\node[anchor=west] at (12.54,{y}) {{{fmt(m*scale,digits)}}};')
    tex.append(r'\node at (7.42,-.77) {'+ax+r'};\end{tikzpicture}\captionof{figure}{'+title+r'}\end{minipage}\par\medskip')
    return '\n'.join(tex)+'\n'
def matrix_table(title,rows,cols,cells,tag,note,selected=None):
    out=[]
    for a in rows:
        vals=[tag(a)]
        for b in cols:
            val=cells[a,b]
            if selected and (a,b)==selected:val=r'\textbf{'+val+'}'
            vals.append(val)
        out.append(vals)
    return table(title,['学习率']+[str(x) for x in cols],out,note,size='footnotesize')
def typeset(stem,doc):
    tex=DEST/(stem+'.tex')
    tex.write_text(doc.strip()+'\n\\end{document}\n',encoding='utf-8')
    for attempt in range(2):
        p=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape',tex.name],cwd=DEST,capture_output=True)
        if p.returncode:
            print(p.stdout.decode('utf8','replace')[-1500:]);raise RuntimeError('XeLaTeX')
    log=(DEST/(stem+'.log')).read_text(encoding='utf8',errors='replace')
    issues=[line for line in log.splitlines() if 'Overfull' in line or 'Missing character' in line or 'undefined references' in line]
    print(stem, re.findall(r'Output written on .*',log),len(issues),issues[:10],flush=True)
    return issues
