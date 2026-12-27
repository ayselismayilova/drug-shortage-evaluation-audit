"""Draws the paper figures from the CSV tables in out/ (run after audit.py). Writes figures/fig1.pdf and figures/fig2.pdf.
Usage: python3 make_figures.py   (needs matplotlib)"""
import os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O="out/"; os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family":["Liberation Serif","DejaVu Serif"],"font.size":8,"pdf.fonttype":42,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#777","axes.labelcolor":"#111",
 "xtick.color":"#222","ytick.color":"#222","axes.linewidth":.6})
C1,C2="#2a6f97","#c2571a"
# Fig 1 (two columns wide)
f=pd.read_csv(O+"fda_protocols.csv"); d=pd.read_csv(O+"famhp_duration.csv")
fl=["A  bootstrap, then random split","B  random split","C  split, then bootstrap train","D  grouped by generic name","E  chronological 80/20"]
dl=["A  bootstrap, then random split","A2 as A, no Reason/Impact text","B  random split","C  split, then bootstrap train","G  grouped by company event","D  grouped by substance","E  chronological 80/20"]
fig,ax=plt.subplots(1,2,figsize=(7.1,2.2),gridspec_kw={"width_ratios":[5,6]},constrained_layout=True)
def dots(a,labels,v,sd,c,xl,xlim,tx,ticks):
    y=list(range(len(labels)))[::-1]
    a.errorbar(v,y,xerr=sd,fmt="o",color=c,ecolor=c,capsize=2,ms=4,lw=1)
    for yi,vi in zip(y,v): a.text(tx,yi,f"{vi:.3f}",ha="left",va="center",fontsize=8)
    a.set_yticks(y); a.set_yticklabels(labels); a.set_xlabel(xl); a.set_xlim(*xlim); a.set_xticks(ticks)
    a.grid(axis="x",color="#e6e6e6",lw=.5); a.set_axisbelow(True)
dots(ax[0],fl,f.AUC,f.AUC_sd,C1,"AUC (mean ± sd over seeds)",(0.55,1.1),0.955,[0.6,0.7,0.8,0.9,1.0])
ax[0].set_title("(a) FDA, shortage status",loc="left",fontsize=8.5,fontweight="bold")
dots(ax[1],dl,d.R2,d.R2_sd,C2,"R-squared of duration (mean ± sd)",(-0.05,1.35),1.12,[0,0.25,0.5,0.75,1.0])
ax[1].set_title("(b) FAMHP, shortage duration",loc="left",fontsize=8.5,fontweight="bold")
plt.savefig("figures/fig1.pdf"); plt.close()
# Figure 2: (a) paired AUC differences, (b) FDA SHAP shares, (c) FAMHP SHAP shares

rows=[("FDA, no update_type: text − struct","fda_paired_without_update_type",0),
("FDA, with update_type: text − struct","fda_paired_with_update_type",0),
("FDA: TF-IDF − Count","fda_paired_with_update_type",2),
("FAMHP static: text − struct","famhp_paired_static",1),
("FAMHP static: TF-IDF − Count","famhp_paired_static",2),
("FAMHP + reason: text − struct","famhp_paired_with_reason",1),
("FAMHP + reason: TF-IDF − Count","famhp_paired_with_reason",2)]

fig=plt.figure(figsize=(7.1,2.35))
gs=fig.add_gridspec(2,2,width_ratios=[1.1,1],left=0.235,right=0.985,top=0.92,bottom=0.17,wspace=0.62,hspace=0.75)
a=fig.add_subplot(gs[:,0]); n=len(rows)
for i,(lab,fn,k) in enumerate(rows):
    r=pd.read_csv(O+fn+".csv").iloc[k]; y=n-1-i
    c=C1 if lab.startswith("FDA") else C2
    sig=(r.lo>0) or (r.hi<0)
    a.plot([r.lo,r.hi],[y,y],color=c,lw=1.3); a.plot(r.dAUC,y,"o",color=c,ms=4.5,mfc=c if sig else "white",mew=1)
a.axvline(0,color="#555",lw=.7,ls="--")
a.set_yticks(range(n)[::-1]); a.set_yticklabels([r[0] for r in rows],fontsize=7); a.set_xlabel("Paired AUC difference (95% interval)")
a.grid(axis="x",color="#e6e6e6",lw=.5); a.set_axisbelow(True)
a.text(0.99,0.02,"filled: interval excludes 0",transform=a.transAxes,ha="right",fontsize=7,color="#444")
a.set_title("(a) Text versus structured, TF-IDF versus count",loc="left",fontsize=8.5,fontweight="bold")
for j,(fn,c,t) in enumerate([("fda_shap_groups",C1,"(b) FDA, share of mean |SHAP| (%)"),("famhp_shap_groups",C2,"(c) FAMHP, share of mean |SHAP| (%)")]):
    b=fig.add_subplot(gs[j,1])
    s=pd.read_csv(O+fn+".csv",index_col=0).iloc[:,0].sort_values()
    nm={"brand":"brand name","category":"therapeutic category","struct":"structured columns","company":"company","substance":"substance",
        "name":"product name","atc struct":"ATC structure","atc name":"ATC name"}
    b.barh([nm[i] for i in s.index],s.values,color=c,height=.65)
    for i,v in enumerate(s.values): b.text(v+.008,i,f"{100*v:.1f}%",va="center",fontsize=7)
    b.set_title(t,loc="left",fontsize=8.5,fontweight="bold"); b.set_xlim(0,.58); b.set_xticks([0,.1,.2,.3,.4,.5]); b.set_xticklabels(["0","10","20","30","40","50"]); b.tick_params(labelsize=7)
plt.savefig("figures/fig2.pdf"); plt.close()
