"""Petits réseaux au hasard : ONNX -> Aidge (avec ou sans recettes) -> ONNX, comparés dans onnxruntime.
Un processus par cas. Usage : export_chaines.py <graine de départ> <nombre>"""
import sys,os,tempfile,multiprocessing as mp
from collections import Counter
import numpy as np,onnx,onnxruntime as ort
from onnx import helper as h,numpy_helper as nh
import aidge_core,aidge_backend_cpu,aidge_onnx
def reseau(g):
    r=np.random.default_rng(g);f=lambda *s:r.normal(size=s).astype("f");N=[];I=[];c=int(r.integers(2,5));s=[2,c,8,8];t="x";k=[0];desc=[]
    def n(op,ins,**a):
        k[0]+=1;o=f"t{k[0]}";N.append(h.make_node(op,ins,[o],name=f"n{k[0]}",**a));desc.append(op);return o
    def cst(a): k[0]+=1;m=f"c{k[0]}";I.append(nh.from_array(np.asarray(a),m));return m
    for _ in range(int(r.integers(2,6))):
        ops=["Relu","Sigmoid","AddC","MulC","Residu","Concat","Transpose","Slice","Softmax","Split","ReduceMean","Clip","LeakyRelu"]
        if len(s)==4: ops+=["Conv","ConvBN","MaxPool","AveragePool","GAP","Flatten","Pad","DWConv"]*2
        if len(s)==2: ops+=["Gemm","MatMulAdd"]*3
        o=ops[r.integers(len(ops))]
        if o in("Relu","Sigmoid","LeakyRelu"): t=n(o,[t])
        elif o=="Clip": t=n(o,[t,cst(np.float32(-.5)),cst(np.float32(.8))])
        elif o in("AddC","MulC"): t=n(o[:3],[t,cst(f(*([s[1]]+[1]*(len(s)-2))))])
        elif o=="Residu": t=n("Add",[t,n("Relu",[t])])
        elif o=="Concat": t=n("Concat",[t,n("Sigmoid",[t])],axis=1);s[1]*=2
        elif o=="Transpose":
            p=[0]+[int(i)+1 for i in r.permutation(len(s)-1)];t=n("Transpose",[t],perm=p);s=[s[i] for i in p]
        elif o=="Slice" and s[1]>2: t=n("Slice",[t,cst(np.array([1])),cst(np.array([s[1]])),cst(np.array([1]))]);s[1]-=1
        elif o=="Split" and s[1]%2==0:
            k[0]+=1;a,b=f"t{k[0]}a",f"t{k[0]}b";N.append(h.make_node("Split",[t,cst(np.array([s[1]//2]*2))],[a,b],name=f"n{k[0]}",axis=1));desc.append("Split");t=n("Mul",[a,b]);s[1]//=2
        elif o=="Softmax": t=n(o,[t],axis=int(r.integers(1,len(s))))
        elif o=="ReduceMean" and len(s)>2: t=n(o,[t],axes=[len(s)-1],keepdims=0);s=s[:-1]
        elif o in("Conv","ConvBN","DWConv") and min(s[2:])>=3:
            q=int(r.integers(2,5)) if o!="DWConv" else s[1];p=int(r.integers(0,2));gr=1 if o!="DWConv" else s[1]
            t=n("Conv",[t,cst(f(q,s[1]//gr,3,3))]+([cst(f(q))] if r.random()<.6 else []),kernel_shape=[3,3],pads=[p]*4,group=gr);s=[s[0],q,s[2]-2+2*p,s[3]-2+2*p]
            if o=="ConvBN": t=n("BatchNormalization",[t,cst(np.abs(f(q))+.5),cst(f(q)),cst(f(q)),cst(np.abs(f(q))+.5)])
        elif o in("MaxPool","AveragePool") and min(s[2:])>=2: t=n(o,[t],kernel_shape=[2,2],strides=[2,2]);s[2]//=2;s[3]//=2
        elif o=="GAP": t=n("GlobalAveragePool",[t]);s[2]=s[3]=1
        elif o=="Flatten": t=n(o,[t]);s=[s[0],s[1]*s[2]*s[3]]
        elif o=="Pad": t=n(o,[t,cst(np.array([0,0,1,0,0,0,1,2]))]);s[2]+=2;s[3]+=2
        elif o=="Gemm": t=n(o,[t,cst(f(s[1],5)),cst(f(5))]);s[1]=5
        elif o=="MatMulAdd": t=n("Add",[n("MatMul",[t,cst(f(s[1],4))]),cst(f(4))]);s[1]=4
    if not N: t=n("Relu",[t])
    m=h.make_model(h.make_graph(N,"g",[h.make_tensor_value_info("x",1,[2,c,8,8])],[h.make_empty_tensor_value_info(t)],I),opset_imports=[h.make_opsetid("",17)],ir_version=8)
    return m,f(2,c,8,8),desc
R=[None,"remove_flatten","matmul_to_fc","fuse_batchnorm","constant_folding","simplify_graph"]
def un(q,g):
    os.dup2(os.open(os.devnull,os.O_WRONLY),2);os.dup2(2,1);m,x,d=reseau(g);so=ort.SessionOptions();so.intra_op_num_threads=1;so.log_severity_level=4
    J=lambda b:ort.InferenceSession(b,so,providers=["CPUExecutionProvider"])
    def fin(e): q.put((e,"+".join(d)))
    try: ref=J(m.SerializeToString()).run(None,{"x":x})[0]
    except Exception as e: return fin("ort refuse")
    ok=lambda a:a.size==ref.size and np.allclose(a.ravel(),ref.ravel(),atol=1e-3,rtol=1e-3)
    rec=R[g%len(R)];G=aidge_onnx.convert_onnx_to_aidge(m);G.set_backend("cpu");G.forward_dims([list(x.shape)],True)
    if rec and hasattr(aidge_core,rec):
        try: getattr(aidge_core,rec)(G);G.set_backend("cpu");G.forward_dims([list(x.shape)],True)
        except Exception as e: return fin("base")
    elif rec: rec+=" (absente)"
    try:
        out=aidge_core.SequentialScheduler(G).forward(data=[aidge_core.Tensor(x.copy())])
        if not ok(np.array(out[0])): return fin("base")
    except Exception: return fin("base")
    for op in(17,13,21):
        with tempfile.TemporaryDirectory() as t:
            try: aidge_onnx.export_onnx(G,t+"/m.onnx",opset=op)
            except Exception as e: return fin(f"[{rec} op{op}] EXPORT ERREUR "+str(e).replace("\n"," ")[:120])
            try: E=J(t+"/m.onnx");r=E.run(None,{E.get_inputs()[0].name:x})
            except Exception as e: return fin(f"[{rec} op{op}] INVALIDE "+str(e).replace("\n"," ")[-140:])
            if len(r)!=1: return fin(f"[{rec} op{op}] {len(r)} SORTIES")
            if r[0].shape!=ref.shape: return fin(f"[{rec} op{op}] FORME {r[0].shape}/{ref.shape}")
            if not ok(r[0]): return fin(f"[{rec} op{op}] FAUX")
    fin("juste")
C=Counter();print("aidge_onnx",aidge_onnx.__file__)
for g in range(int(sys.argv[1]),int(sys.argv[1])+int(sys.argv[2])):
    q=mp.SimpleQueue();p=mp.get_context("fork").Process(target=un,args=(q,g));p.start();p.join(15)
    if p.is_alive(): p.kill();p.join();e,d="BLOQUE",""
    elif p.exitcode or q.empty(): e,d=f"PLANTAGE {p.exitcode}",""
    else: e,d=q.get()
    b=e in("juste","ort refuse","base");C[e if b else "PROBLEME"]+=1
    if not b: print("PB",g,e,"<",d,flush=True)
print("BILAN",dict(C))
