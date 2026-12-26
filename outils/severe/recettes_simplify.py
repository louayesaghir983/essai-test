"""Compare simplify_graph (CPU) à onnxruntime sur de petits graphes. Usage : python recettes_simplify.py [cas]"""
import sys,os,json,signal,numpy as np,onnx,onnxruntime as ort
from onnx import helper as h, numpy_helper as nh
import aidge_core,aidge_backend_cpu,aidge_onnx,aidge_benchmark as bench
from aidge_core.recipes import _simplify
from aidge_onnx import convert_onnx_to_aidge
aidge_core.Log.set_console_level(aidge_core.Level.Fatal)
rng=np.random.default_rng(0); f=lambda *s:rng.standard_normal(s).astype(np.float32); I=lambda *v:np.array(v,np.int64); F=lambda v:np.array(v,np.float32)
N=lambda t,i,o,**a:h.make_node(t,i.split(),o.split(),name=t+o.replace(" ",""),**a)
Z=lambda *s:np.zeros(s,np.float32); O=lambda *s:np.ones(s,np.float32)
C={}
def c(name,shape,nodes,**k): C[name]=(shape,nodes,k)
for sh,ax in [((2,3),1),((2,3,4),2),((2,3,4),1),((2,3,4,5),3),((2,3),0),((2,3,4),-1)]: c(f"flatten{sh}{ax}",sh,[N("Relu","x","a"),N("Flatten","a","o",axis=ax)])
for op,v in [("Add",0),("Sub",0),("Mul",1),("Div",1),("Pow",1)]:
    c(f"{op}_neutre",(2,3),[N(op,"x k","o"),],k=np.full((3,),v,np.float32)); c(f"{op}_elargit",(3,),[N("Relu","x","a"),N(op,"a k","o")],k=np.full((2,3),v,np.float32)); c(f"{op}_elargit_1",(1,3),[N("Relu","x","a"),N(op,"a k","o")],k=np.full((4,1),v,np.float32))
c("Sub_gauche0",(2,3),[N("Sub","k x","o")],k=Z(3)); c("Div_gauche1",(2,3),[N("Div","k x","o")],k=O(3))
c("Add_mixte",(2,3),[N("Add","x k","o")],k=F([0,1,0])); c("Mul_mixte",(2,3),[N("Mul","x k","o")],k=F([1,2,1]))
c("reshape2",(2,3,4),[N("Reshape","x s1","a"),N("Reshape","a s2","o")],s1=I(6,4),s2=I(4,6)); c("reshape2_zero",(2,3,4),[N("Reshape","x s1","a"),N("Reshape","a s2","o")],s1=I(6,4),s2=I(0,2,2)); c("reshape2_zero_m1",(2,3,4),[N("Reshape","x s1","a"),N("Reshape","a s2","o")],s1=I(4,6),s2=I(0,-1,2))
c("reshape_partage",(2,3,4),[N("Reshape","x s1","a"),N("Reshape","a s2","b"),N("Relu","a","r"),N("Reshape","r s2","d"),N("Add","b d","o")],s1=I(6,4),s2=I(4,6))
c("reshape_nop0",(2,3,4),[N("Relu","x","a"),N("Reshape","a s","o")],s=I(0,0,4)); c("relu2",(2,3),[N("Relu","x","a"),N("Relu","a","o")]); c("relu2_partage",(2,3),[N("Relu","x","a"),N("Relu","a","b"),N("Add","a b","o")]); c("round_ceil",(2,3),[N("Round","x","a"),N("Ceil","a","b"),N("Ceil","b","o")])
c("transpose2",(2,3,4),[N("Transpose","x","a",perm=[1,2,0]),N("Transpose","a","o",perm=[2,1,0])]); c("transpose3",(2,3,4,5),[N("Transpose","x","a",perm=[1,2,3,0]),N("Transpose","a","b",perm=[3,0,2,1]),N("Transpose","b","o",perm=[1,0,3,2])]); c("transpose_inv",(2,3,4),[N("Transpose","x","a",perm=[1,2,0]),N("Transpose","a","b",perm=[2,0,1]),N("Relu","b","o")]); c("transpose_partage",(3,3),[N("Transpose","x","a",perm=[1,0]),N("Transpose","a","b",perm=[1,0]),N("Add","a b","o")]); c("transpose_nop",(2,3,4),[N("Relu","x","r"),N("Transpose","r","o",perm=[0,1,2])])
for ta in(0,1):
  for tb in(0,1): c(f"tgemm{ta}{tb}",(3,4),[N("Transpose","x","a",perm=[1,0]),N("Gemm","a w b","o",transA=ta,transB=tb,alpha=.5,beta=2.)],w=f(*((3,5) if not ta else (4,5))[::-1 if tb else 1]),b=f(5))
c("concat2",(2,3),[N("Relu","x","r"),N("Concat","x r","a",axis=1),N("Concat","a r","o",axis=1)]); c("concat2_axes",(3,3),[N("Relu","x","r"),N("Concat","x r","a",axis=1),N("Concat","a a","o",axis=0)]); c("concat2_ordre",(2,3),[N("Relu","x","r"),N("Neg","x","n"),N("Concat","r x","a",axis=-1),N("Concat","n a r","o",axis=1)]); c("concat_partage",(2,3),[N("Neg","x","n"),N("Concat","x n","a",axis=1),N("Concat","a a","o",axis=1)]); c("concat1",(2,3),[N("Relu","x","r"),N("Concat","r","o",axis=0)])
for ax,un in [((1,),(1,)),((1,2),(1,2)),((2,),(1,)),((0,),(0,)),((-1,),(2,)),((1,2),(0,1))]: c(f"reduce_unsq{ax}{un}",(2,3,4),[N("ReduceMean","x ax","a",keepdims=0),N("Unsqueeze","a un","o")],ax=I(*ax),un=I(*un))
for op in ("ReduceMean","ReduceSum","ReduceMax"):
  for ax,kd in [((2,3),1),((2,3),0),((1,2),1),((-1,-2),1),((1,2,3),1),((3,),1)]: c(f"{op}{ax}{kd}",(2,3,4,5),[N(op,"x ax","o",keepdims=kd)],ax=I(*ax))
c("ReduceMean3d",(2,3,4),[N("ReduceMean","x ax","o",keepdims=1)],ax=I(2)); c("ReduceMean2d",(2,3),[N("ReduceMean","x ax","o",keepdims=1)],ax=I(1))
for op in ("Sigmoid","Relu","Softmax","Exp","Neg","Abs","HardSigmoid"): c(f"{op}_argmax",(3,6),[N(op,"x","a"),N("ArgMax","a","o",axis=1,keepdims=0)])
c("softmax_argmax_axe",(3,6),[N("Softmax","x","a",axis=0),N("ArgMax","a","o",axis=1,keepdims=0)]); c("mulneg_argmax",(3,6),[N("Mul","x k","a"),N("ArgMax","a","o",axis=1,keepdims=0)],k=F(-2)); c("mulvec_argmax",(3,6),[N("Mul","x k","a"),N("ArgMax","a","o",axis=1,keepdims=0)],k=np.abs(f(6)))
c("pad_conv",(1,2,6,6),[N("Pad","x p","a"),N("Conv","a w","o")],p=I(0,0,1,2,0,0,0,1),w=f(3,2,3,3)); c("pad_conv_pad",(1,2,6,6),[N("Pad","x p","a"),N("Conv","a w","o",pads=[1,1,1,1])],p=I(0,0,1,2,0,0,0,1),w=f(3,2,3,3)); c("pad1_conv",(1,2,6,6),[N("Pad","x p v","a"),N("Conv","a w","o")],p=I(0,0,1,1,0,0,1,1),v=F(1.5),w=f(3,2,3,3)); c("padrefl_conv",(1,2,6,6),[N("Pad","x p","a",mode="reflect"),N("Conv","a w","o")],p=I(0,0,1,1,0,0,1,1),w=f(3,2,3,3)); c("padcanal_conv",(1,2,6,6),[N("Pad","x p","a"),N("Conv","a w","o")],p=I(0,1,1,1,0,0,1,1),w=f(3,3,3,3)); c("pad_partage",(1,2,6,6),[N("Pad","x p","a"),N("Conv","a w","b"),N("ReduceMean","a ax","m"),N("Add","b m","o")],p=I(0,0,1,1,0,0,1,1),w=f(3,2,3,3),ax=I(1,2,3)); c("pad_maxpool",(1,2,6,6),[N("Neg","x","n"),N("Pad","n p","a"),N("MaxPool","a","o",kernel_shape=[2,2])],p=I(0,0,1,1,0,0,1,1)); c("pad_avgpool",(1,2,6,6),[N("Pad","x p","a"),N("AveragePool","a","o",kernel_shape=[3,3])],p=I(0,0,1,1,0,0,1,1)); c("pad0",(2,3),[N("Relu","x","r"),N("Pad","r p","o")],p=I(0,0,0,0))
U=lambda i,o,s:N("Resize",f"{i} r{o} {s}",o,mode="nearest",coordinate_transformation_mode="asymmetric",nearest_mode="floor")
c("resize_somme",(1,2,3,3),[N("Neg","x","n"),U("x","a","s"),U("n","b","s"),N("Relu","b","bb"),N("Add","a b","o")],ra=F([]),rb=F([]),s=F([1,1,2,2])); c("resize_somme2",(1,2,4,4),[N("AveragePool","x","p",kernel_shape=[2,2],strides=[2,2]),U("x","a","s"),U("p","b","t"),N("Sum","a b","o")],ra=F([]),rb=F([]),s=F([1,1,2,2]),t=F([1,1,4,4]))
for b in(0,1): c(f"bn_conv{b}",(2,2,5,5),[N("Conv","x w b" if b else "x w","a"),N("BatchNormalization","a sc bi me va","o",epsilon=.01)],w=f(3,2,3,3),b=f(3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1)
c("bn_conv_partage",(2,2,5,5),[N("Conv","x w","a"),N("BatchNormalization","a sc bi me va","b"),N("Add","a b","o")],w=f(3,2,3,3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1); c("bn_gemm",(4,5),[N("Gemm","x w b","a",transB=1),N("BatchNormalization","a sc bi me va","o")],w=f(3,5),b=f(3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1); c("bn_convT",(1,2,5,5),[N("ConvTranspose","x w b","a"),N("BatchNormalization","a sc bi me va","o")],w=f(2,3,3,3),b=f(3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1); c("bn_convdw",(1,3,5,5),[N("Conv","x w b","a",group=3),N("BatchNormalization","a sc bi me va","o")],w=f(3,1,3,3),b=f(3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1)
c("bn_conv_poids_partages",(1,2,5,5),[N("Conv","x w","a",pads=[1,1,1,1]),N("BatchNormalization","a sc bi me va","b"),N("Conv","x w","d",pads=[1,1,1,1]),N("Add","b d","o")],w=f(3,2,3,3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1)
for sc in((2,3,4),(4,),(3,4),(3,1),()): c(f"layernorm{sc}",(2,3,4),[N("ReduceMean","x ax","m"),N("Sub","x m","d"),N("Pow","d p","q"),N("ReduceMean","q ax","v"),N("Add","v e","ve"),N("Sqrt","ve","s"),N("Div","d s","y"),N("Mul","y g","yg"),N("Add","yg b","o")],ax=I(-1),p=F(2),e=F(.01),g=np.asarray(f(*sc),np.float32),b=np.asarray(f(*sc),np.float32))
for k in (2.,3.): c(f"layernorm_pow{k}",(2,3,4),[N("ReduceMean","x ax","m"),N("Sub","x m","d"),N("Pow","d p","q"),N("ReduceMean","q ax","v"),N("Add","v e","ve"),N("Abs","ve","av"),N("Sqrt","av","s"),N("Div","d s","y"),N("Mul","y g","yg"),N("Add","yg b","o")],ax=I(-1),p=F(k),e=F(.01),g=f(4),b=f(4))
for a1,a2,a3 in((2**.5,1.,.5),(2.,1.,.5),(2**.5,2.,.5),(2**.5,1.,.25)): c(f"gelu{a1:.2f}_{a2}_{a3}",(2,3),[N("Div","x r","a"),N("Erf","a","b"),N("Add","b u","d"),N("Mul","x d","e"),N("Mul","e t","o")],r=F(a1),u=F(a2),t=F(a3))
c("somme3",(2,3),[N("Neg","x","n"),N("Add","x n","a"),N("Add","a k","o")],k=f(3)); c("cast_nop",(2,3),[N("Relu","x","r"),N("Cast","r","o",to=1)]); c("cast_int",(2,3),[N("Cast","x","a",to=7),N("Cast","a","o",to=1)]); c("identites",(2,3),[N("Identity","x","a"),N("Identity","a","b"),N("Add","a b","o")])
c("mm_echelle",(2,3,4),[N("Transpose","x","t",perm=[0,2,1]),N("MatMul","x t","m"),N("Div","m k","d"),N("Softmax","d","s",axis=-1),N("MatMul","s x","o")],k=F(2)); c("mm_softmax_axe",(3,3,4),[N("Transpose","x","t",perm=[0,2,1]),N("MatMul","x t","m"),N("Div","m k","d"),N("Softmax","d","s",axis=1),N("MatMul","s x","o")],k=F(2))
for op,v in [("Add",0),("Mul",1)]: c(f"{op}_neutre_partage",(2,3),[N(op,"x k","a"),N("Concat","a k","o",axis=0)],k=np.full((2,3),v,np.float32)); c(f"{op}_elargit_gauche",(3,),[N("Relu","x","a"),N(op,"k a","o")],k=np.full((2,3),v,np.float32)); c(f"{op}_neutre_1elt",(2,3),[N("Relu","x","a"),N(op,"k a","o")],k=np.full((1,),v,np.float32))
c("bn_params_partages",(1,2,5,5),[N("Conv","x w","a"),N("BatchNormalization","a sc bi me va","b"),N("Conv","x w2","d"),N("BatchNormalization","d sc bi me va","e"),N("Add","b e","o")],w=f(3,2,3,3),w2=f(3,2,3,3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1)
c("bn_biais_partage",(1,2,5,5),[N("Conv","x w b","a"),N("BatchNormalization","a sc bi me va","d"),N("Conv","x w2 b","e"),N("Add","d e","o")],w=f(3,2,3,3),w2=f(3,2,3,3),b=f(3),sc=f(3),bi=f(3),me=f(3),va=np.abs(f(3))+.1)
C.pop("pad_maxpool")  # onnxruntime se trompe (fusionne Pad et MaxPool), pas Aidge
if __name__=="__main__":
    only=sys.argv[1:] or list(C); nok=0
    for name in only:
        shape,nodes,k=C[name]; r,w=os.pipe(); pid=os.fork()
        if pid==0:
            signal.alarm(int(os.environ.get("DELAI","30"))); dn=os.open(os.devnull,os.O_WRONLY); os.dup2(dn,1); os.dup2(dn,2)
            def out(s): os.write(w,s.encode()); os._exit(0)
            try:
                x=f(*shape)
                g=h.make_graph(nodes,"g",[h.make_tensor_value_info("x",1,x.shape)],[h.make_empty_tensor_value_info("o")],[nh.from_array(np.asarray(a),n) for n,a in k.items()])
                m=onnx.shape_inference.infer_shapes(h.make_model(g,opset_imports=[h.make_opsetid("",18)],ir_version=8))
                so=ort.SessionOptions(); so.intra_op_num_threads=1; so.log_severity_level=4
                try: ref=ort.InferenceSession(m.SerializeToString(),so,providers=["CPUExecutionProvider"]).run(None,{"x":x})[0]
                except Exception as e: out("ORT "+str(e)[-150:])
                def go():
                    try:
                        y=np.asarray(bench.compute_output("aidge_backend_cpu",model=convert_onnx_to_aidge(m),inputs=[bench.NamedTensor("x",x)])[0])
                        return "ok" if y.shape==ref.shape and np.allclose(y,ref,rtol=1e-3,atol=1e-4,equal_nan=True) else f"DIFF {ref.shape}->{y.shape}"
                    except Exception as e: return "ERR "+str(e).strip()[-130:]
                R=list(_simplify.RECIPES); res={go() for _ in range(4)}
                if res=={"ok"}: out("ok")
                base=None; coupable=[]
                _simplify.RECIPES[:]=[]; base=go()
                if base=="ok":
                    for q in R:
                        _simplify.RECIPES[:]=[z for z in R if z is not q]
                        if {go() for _ in range(3)}=={"ok"}: coupable.append(q.__name__)
                out(f"{sorted(res)} | sans recettes : {base[:90]} | coupable : {coupable}")
            except BaseException as e: out("SCRIPT "+repr(e)[:200])
        os.close(w); d=b""
        while (b:=os.read(r,4096)): d+=b
        os.close(r); _,st=os.waitpid(pid,0); d=d.decode() or f"PLANTAGE signal {os.WTERMSIG(st)}"
        if d=="ok": nok+=1
        else: print("RES",name,d.replace("\n"," "),flush=True)
    print("RES total",nok,"ok /",len(only))
