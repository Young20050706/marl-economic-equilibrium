"""Regenerate the appendix plots from public tables. No model checkpoints needed."""
import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import numpy as np
from verify import read, avg, group

INK, SEA, RUST, SLATE, GRID, PALE = "#132C43", "#007875", "#BB501F", "#556D7F", "#D9E2E7", "#F0F4F6"
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":9.2,"text.color":INK,"axes.labelcolor":INK,
    "xtick.color":SLATE,"ytick.color":SLATE,"axes.titleweight":"bold",
    "axes.titlesize":10.8,"axes.titlepad":10,"xtick.labelsize":8.8,"ytick.labelsize":8.8,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":GRID,"axes.axisbelow":True,"legend.frameon":False,
    "legend.fontsize":8.6,"xtick.major.size":0,"ytick.major.size":0,
    "xtick.major.pad":6,"ytick.major.pad":4,"pdf.fonttype":42,"axes.unicode_minus":True,
})
def grid(ax,title):
    ax.set_title(title,loc="left")
    ax.grid(axis="y",color=GRID,lw=.65)

def pair(height=2.8,ratio=(1,1),space=.29):
    f,axes=plt.subplots(1,2,figsize=(7.35,height),gridspec_kw={"width_ratios":ratio})
    f.subplots_adjust(left=.072,right=.981,top=.855,bottom=.19,wspace=space)
    return f,axes

def dots(ax,x,y,color,width=.14):
    ax.scatter(x+np.linspace(-width,width,len(y)),sorted(y),s=11,color=color,
               alpha=.46,zorder=2,linewidths=0)

def memory():
    d=group([r for r in read("A/memory") if r["market"]=="price"],"algorithm","role","memory")
    f,axes=pair(2.85)
    for ax,a,title in zip(axes,["reinforce","mappo"],["REINFORCE","MAPPO"]):
        grid(ax,title+"   /   profit gain (%)")
        ax.set(ylim=(-15,54),yticks=[-10,0,10,20,30,40,50],xlim=(-.48,4.48))
        ax.axhline(0,color=SLATE,lw=.75)
        for i,k in enumerate(("K1","K2","K4","K8","LSTM")):
            y=[100*float(r["delta"]) for r in d[a,"fixed",k]]
            dots(ax,i,y,SEA)
            ax.plot([i-.18,i+.18],[mean(y)]*2,color=INK,lw=2.2)
            ax.scatter(i,avg(d[a,"tuned",k],"delta")*100,s=33,marker="D",lw=1.1,
                       edgecolor=RUST,facecolor="white",zorder=4)
        ax.set_xticks(range(5),["K1","K2","K4","K8","LSTM"])
    f.subplots_adjust(bottom=.23)
    f.legend(handles=[Line2D([],[],marker="o",color=SEA,ls="",label="Fixed: seeds",ms=4),
             Line2D([],[],color=INK,lw=2,label="Fixed: mean"),
             Line2D([],[],marker="D",mfc="white",color=RUST,ls="",ms=5,label="Retuned: mean")],
             ncol=3,loc="lower center",bbox_to_anchor=(.5,-.018))
    return f

def openings():
    tab=group(read("A/opening_seeds"),"memory")
    f,(a,b)=pair(2.76,space=.33)
    grid(a,"Matched histories   /   mean price")
    grid(b,"Random histories   /   K8 paths (%)")
    for k,col in [("K1",SLATE),("K8",SEA)]:
        for r in tab[k]:
            a.plot([0,1],[float(r["init1"]),float(r["init2"])],lw=.65,c=col,alpha=.28)
        v=[avg(tab[k],s) for s in ("init1","init2")]
        a.plot([0,1],v,"o-",color=col,lw=1.7,ms=5)
        for i,value in enumerate(v):
            if k=="K1" and not i:
                continue
            a.annotate(f"{k}  {value:.3f}",(i,value),xytext=(2 if not i else -1,9 if k=="K1" or i else -15),
                       ha="left" if not i else "right",color=col,fontweight="bold",textcoords="offset points",fontsize=8.5)
    a.set(ylim=(1.4,2.09),xlim=(-.16,1.16),yticks=[1.4,1.6,1.8,2.0])
    a.set_xticks([0,1],["Low start","High start"])
    d=[float(r["base"]) for r in read("A/opening_paths") if r["memory"]=="K8"]
    weights=np.full(len(d),100/len(d))
    b.hist(d,bins=np.arange(1.42,2.12,.04),weights=weights,color=SEA,rwidth=.87)
    b.axvline(1.75,color=SLATE,ls="--",lw=1)
    b.text(1.76,85,"1.75",color=SLATE,fontsize=8)
    b.set(ylim=(0,95),xlim=(1.39,2.12),xticks=[1.4,1.6,1.8,2],yticks=[0,20,40,60,80])
    b.set_xlabel("Mean price over 512 periods",labelpad=4,fontsize=8.5)
    high=100*sum(x>1.75 for x in d)/len(d)
    for x,y in [(1.48,100-high),(2,high)]:
        b.text(x,y+3,f"{y:.2f}%",ha="center",fontsize=9,weight="bold")
    return f

def roles():
    d=sorted(read("B/coordination"),key=lambda r:(r["kind"],r["initial8"],r["seed"]))
    f,(a,b)=pair(3.38,(1.53,1),.14)
    f.subplots_adjust(left=.083,top=.855,bottom=.13)
    a.set_title("Exclusive seller by period",loc="left")
    a.set(xlim=(-.5,12.3),ylim=(11.54,-.6))
    for j,k in enumerate(["Sample","Full"]):
        a.text([8.7,11.2][j],-1.08,k,ha="center",size=8,weight="bold")
    for i,r in enumerate(d):
        for j,v in enumerate(r["initial8"]):
            a.add_patch(Rectangle((j-.47,i-.46),.94,.92,color=SEA if v=="A" else INK,lw=0))
            a.text(j,i,v,color="white",size=8,ha="center",va="center")
        for x,col in [(8.7,"sample_stable"),(11.2,"full_stable")]:
            passed=int(r[col])
            a.scatter(x,i,s=24,facecolor=SEA if passed else "white",edgecolor=SEA if passed else "#A5B7C1",lw=1)
    a.set_yticks(range(12),[r["seed"] for r in d])
    a.set_xticks(range(8),range(1,9))
    a.tick_params(axis="y",labelsize=8)
    b.set_title("Deviation gain   /   yuan per period",loc="left",fontsize=9.2)
    b.set(xlim=(-.00035,.0192),ylim=a.get_ylim(),yticks=[],xticks=[0,.005,.01,.015])
    b.grid(axis="x",color=GRID,lw=.7)
    for i,r in enumerate(d):
        b.hlines(i,0,float(r["gain"]),color=RUST,lw=1.3)
        b.scatter(float(r["gain"]),i,s=24,color=RUST,zorder=3,lw=0)
    for ax in (a,b):
        ax.axhline(6.5,lw=.85,c=SLATE)
    return f

def funding():
    f,(a,b)=pair(3.58,(1,1),.32)
    d=read("B/funding_grid")
    f.subplots_adjust(left=.085,bottom=.215,top=.87,right=.985)
    def base(ax,x,title):
        ax.set_title(title,loc="left",fontsize=10.2)
        ax.set_xticks(range(len(x)),[f"{k:.2f}" for k in x],rotation=45)
        ax.set_yticks(range(len(x)),[f"{k:.2f}" for k in x])
        ax.tick_params(axis="both",labelsize=7.65,pad=3)
        ax.set_xlabel("Seller A",fontsize=8.5,labelpad=2)
        ax.set_ylabel("Seller B",fontsize=8.5)
        ax.set_xticks(np.arange(-.5,len(x)),minor=True)
        ax.set_yticks(np.arange(-.5,len(x)),minor=True)
        ax.grid(which="minor",color="white",lw=1.25)
        ax.tick_params(which="minor",left=False,bottom=False)
        ax.spines["bottom"].set_visible(False)
    raw={(round(float(r["pv_A"]),2),round(float(r["pv_B"]),2)):r for r in d if r["algorithm"]=="reinforce"}
    x=sorted(set(k[0] for k in raw))
    lookup={"neither":0,"A":1,"B":2,"none":3,"A|B":4}
    mat=np.array([[lookup[raw[j,i]["pure_profiles"]] for j in x] for i in x])
    a.imshow(mat,origin="lower",aspect="auto",vmin=0,vmax=4,
             cmap=ListedColormap(["#E4EAF0",SEA,INK,"#EEC6AB","#CCE7E2"]))
    for i,j in np.ndindex(mat.shape):
        v=mat[i,j]
        a.text(j,i,["0","A","B","–","AB"][v],color="white" if v in (1,2) else INK,ha="center",va="center",fontsize=7)
    a.add_patch(Rectangle((1.5,1.5),6,6,fill=False,edgecolor=SEA,lw=1.55,zorder=4))
    base(a,x,"Pure equilibria   /   121 markets")
    x=x[2:8]
    b.imshow(np.sign(np.subtract.outer(x,x)),origin="lower",aspect="auto",cmap=ListedColormap([SEA,PALE,INK]))
    for i,u in enumerate(x):
        for j,v in enumerate(x):
            val=raw[v,u]
            t="=" if i==j else ("A" if j>i else "B")+"\n"+f"{100*float(val['a_only' if j>i else 'b_only']):.1f}"
            b.text(j,i,t,ha="center",va="center",color=SLATE if i==j else "white",fontsize=7.8)
    base(b,x,"REINFORCE   /   exclusive seller (%)")
    return f

def production():
    f,(a,b)=pair(2.72,space=.31)
    d=[r for r in read("C/curves") if r["copies"]=="3"]
    h=group(read("C/rewards"),"copies","objective")
    grid(a,"Output per assembler (units / period)")
    grid(b,"Sustained production   /   paths (%)")
    for k,col,name,delta in [("payout",SLATE,"Payout",-.155),("ocf_after_interest",SEA,"Cash flow",.155)]:
        curve=group([r for r in d if r["objective"]==k],"update")
        x=sorted(map(int,curve))
        a.plot(x,[avg(curve[str(v)],"units") for v in x],color=col,label=name,lw=1.9)
        for n in (1,2,3):
            points=[100*float(r["sustained"]) for r in h[str(n),k]]
            center=n+delta
            b.bar(center,mean(points),width=.26,color=col,alpha=.87,zorder=2)
            b.text(center,mean(points)+3,f"{mean(points):.1f}",color=col,weight="bold",ha="center",fontsize=8.1)
    a.set(ylim=(0,3.2),xlim=(0,5000),xticks=range(0,5001,1000),xlabel="PPO updates (three firms per type)")
    a.legend(loc="upper right",fontsize=8)
    b.set(ylim=(0,85),yticks=[0,20,40,60,80],xlim=(.5,3.52),xticks=[1,2,3],xlabel="Firms per type")
    f.subplots_adjust(bottom=.22)
    return f

def coordination():
    d=group(read("C/coordination"),"test","firm")
    f,axes=pair(2.7,space=.36)
    f.subplots_adjust(left=.082,right=.99,bottom=.225)
    for ax,t,title in zip(axes,["rule","rewind"],["Change one rule","Restore the earlier policy"]):
        grid(ax,title+"   /   yuan per firm")
        ax.axhline(0,color=SLATE,lw=.8)
        for j,(field,col,label) in enumerate([("alone",SEA,"Alone"),("all",RUST,"Together")]):
            x=[]
            for typ in "XABC":
                firm_means=[avg(d[t,typ+str(i)],field)-avg(d[t,typ+str(i)],"base") for i in (1,2,3)]
                x.append(mean(firm_means))
            xx=np.arange(4)+(-.17 if j==0 else .17)
            ax.bar(xx,x,.3,color=col,label=label)
            for xi,v in zip(xx,x):
                if abs(xi-3)<.3:
                    ax.annotate(f"{v:+.1f}",(xi,v),xytext=(0,4 if v>0 else -11),ha="center",fontsize=8,
                                fontweight="bold",textcoords="offset points",color=col)
        ax.set_xticks(range(4),list("XABC"))
        ax.set_xlim(-.5,3.67)
    axes[0].set_ylim(-44,22)
    axes[1].set_ylim(-180,420)
    f.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="lower center",bbox_to_anchor=(.5,-.03))
    return f

def exit_event():
    f,(a,b)=pair(2.94,space=.32)
    grid(a,"Exit shock   /   change in units")
    grid(b,"Opening design   /   profit per assembler")
    d=read("C/exit_intervals")
    a.axhline(0,c=SLATE,lw=.85)
    for i,(name,col,label) in enumerate([("市场总成品",RUST,"Market"),("C1与C2合计产量",SEA,"C1 + C2")]):
        g=sorted([r for r in d if r["指标"]==name],key=lambda r:int(r["冲击后期数"]))
        v,lo,hi=(np.array([float(r[k]) for r in g]) for k in ("差值","下限","上限"))
        a.errorbar(np.arange(4)+(-.09 if i==0 else .09),v,[v-lo,hi-v],color=col,
                   fmt="o",capsize=3,ms=5,lw=1.2,label=label)
    a.set(ylim=(-2,1.65),xlim=(-.42,3.42),xlabel="Period since exit")
    a.set_xticks(range(4),[1,8,32,128])
    a.legend(loc="lower left",ncol=2,fontsize=8.2,bbox_to_anchor=(0,-.43))
    d=group(read("C/resources"),"seed")
    for seed,rows in d.items():
        y=[float(r["profit_per_firm"]) for r in rows]
        b.plot(range(3),y,lw=.8,color="#A1B3C2",alpha=.88,marker="o",ms=3)
    g=group(read("C/resources"),"condition")
    for x,k in enumerate(["base","same_firm","same_total"]):
        yy=avg(g[k],"profit_per_firm")
        b.scatter(x,yy,color=SEA,s=49,zorder=4,edgecolor="white",lw=.8)
        b.text(x+.065,yy+12,f"{yy:.1f}",color=SEA,fontsize=8.2,weight="bold")
    b.set_xlim(-.24,2.54)
    b.set_xticks(range(3),["3 firms\nbase","2 firms\n20 each","2 firms\n30 each"])
    b.set_xlabel("Yuan per 100 periods")
    f.subplots_adjust(left=.087,bottom=.29)
    return f

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("generated"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name,fn in (("A2",memory),("A3",openings),("B2",roles),("B3",funding),
                    ("C1",production),("C2",coordination),("C3",exit_event)):
        f=fn()
        f.savefig(args.out/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None},bbox_inches="tight",pad_inches=.055)
        f.savefig(args.out/(name+".png"),dpi=195,bbox_inches="tight",pad_inches=.055)
        plt.close(f)
        print("Rendered",name)

if __name__=="__main__":
    main()
