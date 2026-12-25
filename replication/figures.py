"""Redraw the seven Chinese appendix figures from the released observations."""
import argparse
import os
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
from verify import read, avg, group


def select_fonts():
    """Use installed fonts. No network access or system-wide registration."""
    fonts = {f.name for f in fm.fontManager.ttflist}
    extra = os.getenv("MARL_CJK_FONT")
    if extra:
        fm.fontManager.addfont(extra)
        chinese = fm.FontProperties(fname=extra).get_name()
    else:
        choices = ("KaiTi_GB2312", "KaiTi", "STKaiti", "Kaiti SC", "FandolKai",
                   "Noto Serif CJK SC", "Noto Sans CJK SC", "Source Han Sans SC",
                   "Noto Sans CJK JP", "Songti SC", "Microsoft YaHei", "SimSun", "SimHei",
                   "WenQuanYi Zen Hei", "PingFang SC", "Droid Sans Fallback")
        chinese = next((n for n in choices if n in fonts), None)
    if not chinese:
        raise SystemExit("Set MARL_CJK_FONT to an installed Chinese font file. See README.md.")
    latin = next(n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in fonts)
    return [latin, chinese]


NAVY, ORANGE, SLATE = "#1A476F", "#E58916", "#38536A"
DARK, OTEXT = "#0F243E", "#99510B"
LINE, AXIS = "#D7E1EA", "#758BA0"
HEADER, STRIP, SKY, WHEAT = "#365F91", "#E9EFF6", "#CCE1F0", "#FBF1CF"
LITE, PALE = "#DCECF7", "#FCDFC3"
FONT = select_fonts()
plt.rcParams.update({
    "font.family": FONT, "font.size": 8.8, "text.color": DARK,
    "axes.labelcolor": DARK, "xtick.color": SLATE, "ytick.color": SLATE,
    "axes.titlesize": 9.2, "axes.titleweight": "normal", "axes.titlepad": 6,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": .75,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": AXIS, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 8.3, "xtick.major.size": 2.3, "ytick.major.size": 0,
    "xtick.major.pad": 3, "ytick.major.pad": 3, "pdf.fonttype": 42, "axes.unicode_minus": True,
    "lines.markersize": 4, "axes.labelpad": 3, "savefig.facecolor": "white"
})


def pair(h=2.65, left=.078, right=.985, top=.75, bottom=.17, space=.28, ratio=(1,1)):
    f, axes = plt.subplots(1, 2, figsize=(5.50,h), gridspec_kw={"width_ratios":ratio})
    f.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=space)
    return f, axes


def heading(ax, s):
    ax.set_title(s, color=DARK)
    ax.grid(axis="y",color=LINE,lw=.47)


def legend(f, handles):
    f.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(.5,1),
             handletextpad=.5, handlelength=1.95, columnspacing=1.75, borderaxespad=.1)


def pct(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def memory():
    d = group([r for r in read("A/memory") if r["market"]=="price"],"algorithm","role","memory")
    f, axes = pair(2.42, left=.09, right=.99, top=.759, bottom=.145, space=.31)
    for ax, a, title in zip(axes, ["reinforce","mappo"], ["REINFORCE","MAPPO"]):
        heading(ax, title+" 的标准化利润增益")
        ax.set(ylim=(-15,54), yticks=range(-10,51,10), xlim=(-.46,4.46))
        pct(ax)
        ax.axhline(0,color=AXIS,lw=.65)
        for i,k in enumerate(("K1","K2","K4","K8","LSTM")):
            yy = [100*float(r["delta"]) for r in d[a,"fixed",k]]
            ax.scatter(i+np.linspace(-.14,.14,len(yy)),sorted(yy),s=11,c="#8BAFCA",
                       edgecolors="white",lw=.25,zorder=2)
            ax.plot([i-.23,i+.23],[mean(yy)]*2,color=NAVY,lw=1.85,zorder=3)
            ax.scatter(i,avg(d[a,"tuned",k],"delta")*100,s=21,marker="D",lw=1.1,
                       edgecolor=ORANGE,facecolor="white",zorder=4)
        ax.set_xticks(range(5),["1 期","2 期","4 期","8 期","LSTM"])
    legend(f,[Line2D([],[],marker="o",color="#8BAFCA",ls="",label="固定参数下的单个种子"),
              Line2D([],[],color=NAVY,lw=1.85,label="固定参数均值"),
              Line2D([],[],marker="D",mfc="white",color=ORANGE,ls="",label="重选参数均值")])
    return f


def openings():
    tab = group(read("A/opening_seeds"),"memory")
    f,(a,b) = pair(2.38, top=.843, bottom=.22, left=.071, right=.987, space=.335)
    heading(a,"指定开局下的长期均价（元）")
    heading(b,"八期窗口下的随机开局路径占比")
    for k, col, mk, name in [("K1",NAVY,"o","一期窗口"),("K8",ORANGE,"s","八期窗口")]:
        for r in tab[k]:
            a.plot([0,1],[float(r["init1"]),float(r["init2"])],lw=.45,c=col,alpha=.2)
        v = [avg(tab[k],s) for s in ("init1","init2")]
        a.plot([0,1],v,marker=mk,lw=1.45,mec="white",mew=.4,color=col,label=name)
        for i,value in enumerate(v):
            if i==0 and k=="K1":
                continue
            a.annotate(f"{value:.4f}",(i,value),xytext=(0 if not i else -1,6 if i else -11),
                       ha="left" if not i else "right",color=NAVY if k=="K1" else OTEXT,
                       textcoords="offset points",weight="bold",fontsize=8.2)
    a.set(ylim=(1.375,2.1),xlim=(-.16,1.16),yticks=[1.4,1.6,1.8,2.0])
    a.set_xticks([0,1],["低价开局","高价开局"])
    a.legend(loc="upper left",borderpad=.15,handletextpad=.45,labelspacing=.55)
    base = [float(r["base"]) for r in read("A/opening_paths") if r["memory"]=="K8"]
    weights = np.full(len(base),100/len(base))
    b.hist(base,bins=np.arange(1.42,2.12,.04),weights=weights,color=NAVY,rwidth=.88)
    b.axvline(1.75,color=AXIS,ls=(0,(3,2)),lw=.75)
    b.text(1.765,84,"1.75",color=SLATE,fontsize=8)
    b.set(ylim=(0,97),xlim=(1.37,2.13),xticks=[1.4,1.6,1.8,2],yticks=[0,20,40,60,80])
    pct(b)
    b.set_xlabel("512 期平均报价（元）",fontsize=8.3)
    high = 100*sum(x>1.75 for x in base)/len(base)
    for x,y in [(1.48,100-high),(2,high)]:
        b.text(x,y+3,f"{y:.2f}%",ha="center",fontsize=8,weight="bold",color=NAVY)
    return f


def cell(ax,x,y,w,h,label,fill="white",color=DARK,size=8,bold=False,border="white",lw=.55):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=border,lw=lw,clip_on=False))
    ax.text(x+w/2,y+h/2,label,ha="center",va="center",color=color,size=size,
            fontweight="bold" if bold else "normal",linespacing=1.04)


def roles():
    rec = sorted(read("B/coordination"),key=lambda r:(r["kind"],r["initial8"],r["seed"]))
    f,(a,b) = pair(2.88, left=.005, right=.986, top=.884, bottom=.107, space=.082, ratio=(1.96,1))
    a.set_title("每期唯一赊账的厂商与策略稳定性检验",pad=5)
    b.set_title("单方改策增益（元/期）",pad=5)
    a.set(xlim=(0,15),ylim=(13,0))
    a.axis("off")
    for start,w,txt in [(0,2.28,"种子"),(10.28,2.36,"样本"),(12.64,2.36,"网格")]:
        cell(a,start,0,w,1,txt,HEADER,"white",8.2,True)
    for j in range(8):
        cell(a,2.28+j,0,1,1,str(j+1),HEADER,"white",8.1,True)
    for i,r in enumerate(rec,1):
        cell(a,0,i,2.28,1,r["seed"],STRIP,NAVY,8.05,True)
        for j,v in enumerate(r["initial8"]):
            cell(a,2.28+j,i,1,1,v,LITE if v=="A" else PALE,
                 NAVY if v=="A" else OTEXT,8,True)
        for x,col in [(10.28,"sample_stable"),(12.64,"full_stable")]:
            passed = int(r[col])
            cell(a,x,i,2.36,1,"通过" if passed else "未通过", "#F0F4F8",
                 NAVY if passed else "#697681",7.7)
    b.set(xlim=(0,.0199),ylim=(13,0),yticks=[],xticks=[0,.005,.010,.015])
    b.grid(axis="x",color=LINE,lw=.47)
    for i,r in enumerate(rec,1):
        g = float(r["gain"])
        b.hlines(i+.5,0,g,color=NAVY,lw=1.2)
        b.scatter(g,i+.5,s=13,color=NAVY,zorder=3,lw=0,clip_on=False)
        if r["seed"] in ("9105","9106","9110"):
            b.annotate(f"{g:.5f}",(g,i+.5),textcoords="offset points",
                       xytext=(-5 if g>.012 else 5,-2.5),fontsize=7.6,color=NAVY,
                       ha="right" if g>.012 else "left",
                       bbox=dict(fc="white",ec="none",pad=.35))
    b.tick_params(axis="x",labelsize=7.4)
    for ax in (a,b):
        ax.axhline(8,color=AXIS,lw=.7)
    return f


def funding():
    f,(a,b) = pair(2.82,left=.005,right=.995,top=.871,bottom=.045,space=.078,ratio=(1.13,1))
    d = read("B/funding_grid")
    raw = {(round(float(r["pv_A"]),2),round(float(r["pv_B"]),2)):r for r in d if r["algorithm"]=="reinforce"}
    def frame(ax,x,title,wide):
        ax.axis("off")
        ax.set_title(title,pad=6)
        ax.set(xlim=(0,len(x)+wide),ylim=(len(x)+1,0))
        cell(ax,0,0,wide,1,"B / A",STRIP,NAVY,7.4,True)
        for i,k in enumerate(x):
            cell(ax,wide+i,0,1,1,f"{k:.2f}",STRIP,NAVY,6.95 if len(x)>6 else 7.9,True)
            cell(ax,0,len(x)-i,wide,1,f"{k:.2f}",STRIP,NAVY,7.05 if len(x)>6 else 7.9,True)
    x = sorted(set(k[0] for k in raw))
    frame(a,x,"不同资金条件下的纯策略均衡",1.32)
    styles = {"neither":("0","#F3F5F7",SLATE),"A":("A",SKY,NAVY),
              "B":("B",WHEAT,"#7A500A"),"none":("–","#F3F5F7",SLATE),
              "A|B":("AB","#E5F1F1","#205860")}
    for i,u in enumerate(reversed(x),1):
        for j,v in enumerate(x):
            t,fill,c = styles[raw[v,u]["pure_profiles"]]
            cell(a,j+1.32,i,1,1,t,fill,c,7.4,True)
    a.add_patch(Rectangle((3.32,3),6,6,fc="none",ec=AXIS,lw=.8))
    x=x[2:8]
    frame(b,x,"REINFORCE 的单店赊账概率",1.06)
    for i,u in enumerate(reversed(x),1):
        for j,v in enumerate(x):
            info=raw[v,u]
            if u==v:
                cell(b,1.06+j,i,1,1,"同成本","#F0F3F6",SLATE,7.25)
                continue
            is_A = v>u
            who = "A" if is_A else "B"
            prob = float(info["a_only" if is_A else "b_only"])
            cell(b,1.06+j,i,1,1,who+"\n"+f"{prob:.1%}",SKY if is_A else WHEAT,
                 NAVY if is_A else "#7A500A",7.25,True)
    return f


def production():
    f,(a,b) = pair(2.46,left=.062,right=.988,top=.758,bottom=.205,space=.28)
    d = [r for r in read("C/curves") if r["copies"]=="3"]
    h = group(read("C/rewards"),"copies","objective")
    heading(a,"单家成品厂产量（件/期）")
    heading(b,"持续生产路径占比")
    for k,col,name,delta in [("payout",NAVY,"股东实收",-.191),
                              ("ocf_after_interest",ORANGE,"扣息经营现金流",.191)]:
        curve = group([r for r in d if r["objective"]==k],"update")
        x = sorted(map(int,curve))
        a.plot(x,[avg(curve[str(v)],"units") for v in x],color=col,label=name,lw=1.4)
        for n in (1,2,3):
            points = [100*float(r["sustained"]) for r in h[str(n),k]]
            center = n+delta
            b.bar(center,mean(points),width=.34,color=col,zorder=2)
            b.text(center,mean(points)+2.4,f"{mean(points):.1f}",color=NAVY if delta<0 else OTEXT,
                   weight="bold",ha="center",fontsize=7.65)
    a.set(ylim=(0,3.2),xlim=(0,5000),xticks=[0,1000,2000,3000,4000,5000],
          xlabel="PPO 更新轮数（每类三家）")
    a.xaxis.set_major_formatter("{x:,.0f}")
    a.tick_params(axis="x",labelsize=7.7)
    b.set(ylim=(0,86),yticks=[0,20,40,60,80],xlim=(.49,3.51),xticks=[1,2,3],xlabel="每类企业家数")
    pct(b)
    legend(f,a.get_legend_handles_labels()[0])
    return f


def coordination():
    d = group(read("C/coordination"),"test","firm")
    f,axes = pair(2.18,left=.081,right=.986,top=.734,bottom=.14,space=.32)
    for ax,t,title in zip(axes,["rule","rewind"],["调整一条规则","换回整套早期策略"]):
        heading(ax,title+"（元/家）")
        ax.axhline(0,color=AXIS,lw=.75)
        for j,(field,col,label) in enumerate([("alone",NAVY,"仅本厂调整"),("all",ORANGE,"12 家企业共同调整")]):
            x=[]
            for typ in "XABC":
                firm_means = [avg(d[t,typ+str(i)],field)-avg(d[t,typ+str(i)],"base") for i in (1,2,3)]
                x.append(mean(firm_means))
            xx = np.arange(4)+(-.165 if j==0 else .165)
            ax.bar(xx,x,.30,color=col,label=label)
            xi,v=xx[-1],x[-1]
            ax.annotate(f"{v:+.2f}",(xi,v),xytext=(-2 if j==0 else 1,3 if v>0 else -9),
                        ha="center",fontsize=7.85,fontweight="bold",textcoords="offset points",
                        color=NAVY if not j else OTEXT)
        ax.set_xticks(range(4),["X 厂","A 厂","B 厂","C 厂"])
        ax.set_xlim(-.47,3.73)
    axes[0].set(ylim=(-47,24),yticks=[-40,-20,0,20])
    axes[1].set(ylim=(-190,445),yticks=[-100,0,100,200,300,400])
    legend(f,axes[0].get_legend_handles_labels()[0])
    return f


def exit_event():
    f,(a,b) = pair(2.57,left=.084,right=.988,top=.764,bottom=.214,space=.34)
    heading(a,"退出后的当期产量差（件）")
    heading(b,"成品厂单厂利润（元/百期）")
    d = read("C/exit_intervals")
    a.axhline(0,c=AXIS,lw=.75)
    for i,(name,col,label) in enumerate([("市场总成品",NAVY,"市场总产量"),
                                         ("C1与C2合计产量",ORANGE,"C1 与 C2 合计产量")]):
        g=sorted([r for r in d if r["指标"]==name],key=lambda r:int(r["冲击后期数"]))
        v,lo,hi=(np.array([float(r[k]) for r in g]) for k in ("差值","下限","上限"))
        a.errorbar(np.arange(4)+(-.11 if i==0 else .11),v,[v-lo,hi-v],color=col,
                   fmt="o" if i==0 else "s",capsize=2.6,ms=3.8,lw=1.1,label=label)
    a.set(ylim=(-2.05,1.55),xlim=(-.41,3.41),xlabel="退出后期数",yticks=[-2,-1,0,1])
    a.set_xticks(range(4),[1,8,32,128])
    d=group(read("C/resources"),"seed")
    for seed,obs in d.items():
        values={r["condition"]:float(r["profit_per_firm"]) for r in obs}
        b.plot(range(3),[values[k] for k in ("base","same_firm","same_total")],
               lw=.8,color="#ABBDCD",marker="o",ms=3,markeredgewidth=0)
    g=group(read("C/resources"),"condition")
    for x,k in enumerate(["base","same_firm","same_total"]):
        yy=avg(g[k],"profit_per_firm")
        b.scatter(x,yy,color=NAVY,marker="D",s=24,zorder=4,edgecolor="white",lw=.55)
        b.annotate(f"{yy:.2f}",(x,yy),xytext=(0,7),ha="center",textcoords="offset points",
                   color=NAVY,fontsize=7.6,weight="bold",bbox=dict(fc="white",ec="none",pad=.3))
    b.set(xlim=(-.38,2.38),ylim=(-15,800),yticks=range(0,801,200))
    b.set_xticks(range(3),["三家\n每家 20 元","两家\n每家 20 元","两家\n每家 30 元"])
    legend(f,[Line2D([],[],marker="o",color=NAVY,ls="",label="市场总产量"),
              Line2D([],[],marker="s",color=ORANGE,ls="",label="C1 与 C2 合计产量"),
              Line2D([],[],marker="o",color="#ABBDCD",lw=.9,label="单个种子"),
              Line2D([],[],marker="D",color=NAVY,ms=4.5,ls="",label="均值")])
    return f


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("generated"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    print("Fonts:", " / ".join(FONT))
    for name,fn in (("A2",memory),("A3",openings),("B2",roles),("B3",funding),
                    ("C1",production),("C2",coordination),("C3",exit_event)):
        f=fn()
        f.savefig(args.out/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None},
                  bbox_inches="tight",pad_inches=.04)
        f.savefig(args.out/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.04)
        plt.close(f)
        print("Rendered",name)


if __name__=="__main__":
    main()
