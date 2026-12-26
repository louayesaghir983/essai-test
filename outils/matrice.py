"""Machines de tests selon les suites demandées dans cible.txt. Usage : matrice.py <suites séparées par des virgules>"""
import json,sys
def m(nom,suite,n,np,parts): return dict(nom=nom,suite=suite,n=n,np=np,parts=" ".join(map(str,parts)))
G={"core":[m("core","core",2,2,[0,1])],"cpu":[m("cpu","cpu",4,4,range(4))],"onnx":[m("onnx","onnx",4,4,range(4))],"quant":[m("quant","quant",1,1,[0])],"cpp":[m("cpp-core","cpp",2,1,[0]),m("cpp-cpu","cpp",2,1,[1])],
 "export":[m("autres","autres",1,1,[0]),m("lourd","lourd",1,1,[0])]+[m("ops-"+"abcdef"[i],"ops",24,4,range(4*i,4*i+4)) for i in range(6)]+[m("exp-"+"abcd"[i],"exp",8,2,[2*i,2*i+1]) for i in range(4)],
 "zoo":[m("zoo-reste","zooreste",1,1,[0]),m("zoo-a","zoo",2,1,[0])],"severe":[m("exemples-"+"abc"[i],"exemples",3,1,[i]) for i in range(3)]+[m("hasard","hasard",1,1,[0]),m("reels","reels",1,1,[0])],"unet":[m("zoo-b","zoo",2,1,[1])],"geants":[m("geants-"+"abcd"[i],"geants",4,1,[i]) for i in range(4)]}
s=[x.strip() for x in sys.argv[1].split(",") if x.strip()]
# severe : exemples, réseaux au hasard, vrais modèles, comme sur le PC ; à la demande tant que dev n'y donne pas les mêmes comptes
# unet : 3D U-Net, échec attendu, ~20 Go sur une machine de 16 Go, peut geler la machine : seulement à la demande
if "tout" in s: s=[k for k in G if k not in ("unet","severe")]
if "habituelles" in s: s=[k for k in G if k not in ("geants","unet","severe")]
bad=[x for x in s if x not in G]
if bad or not s: sys.exit(f"suites inconnues : {bad}")
# Les plus longs en premier : 20 machines au plus en même temps
s=[k for k in ("severe","geants","zoo","unet","export") if k in s]+[k for k in s if k not in ("severe","geants","zoo","unet","export")]
print("matrice="+json.dumps({"include":[x for k in s for x in G[k]]}))
