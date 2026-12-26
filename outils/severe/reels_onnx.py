"""Vrais modèles : ONNX -> Aidge -> ONNX vers plusieurs opsets, comparés dans onnxruntime. Usage : reels_onnx.py ; une ligne par cas."""
import os,sys,tempfile,subprocess,numpy as np
H=os.environ["MODELES"];M={n:f"{H}/{f}" for n,f in dict(mnist="mnist_cnn.onnx",yolov11="yolov11n_seg.onnx",lenet="lenet_mnist.onnx",resnet18="resnet18_imagenet_1k.onnx").items()}
def un(nom,op,net):
    import onnx,onnxruntime as ort,aidge_core as a,aidge_backend_cpu,aidge_onnx
    a.Log.set_console_level(a.Level.Fatal);m=onnx.load(M[nom]);e=m.graph.input[0];d=[v.dim_value or 1 for v in e.type.tensor_type.shape.dim]
    x=np.random.default_rng(0).random(d,dtype=np.float32);J=lambda f:ort.InferenceSession(f,providers=["CPUExecutionProvider"])
    ref=J(M[nom]).run(None,{e.name:x})
    if net:
        from aidge_onnx import onnx_cleaner as c
        m=c.clean_onnx(m,c.infer_input_shape(m),"m",compare=False)
    G=aidge_onnx.convert_onnx_to_aidge(m);G.set_backend("cpu");G.forward_dims([d],True)
    with tempfile.TemporaryDirectory() as t:
        aidge_onnx.export_onnx(G,t+"/m.onnx",opset=op);E=J(t+"/m.onnx");r=E.run(None,{E.get_inputs()[0].name:x})
    assert len(r)==len(ref),f"{len(r)} sorties au lieu de {len(ref)}"
    # l'ordre des sorties peut changer : chaque sortie attendue doit exister, même forme et mêmes valeurs
    for v in ref: assert any(w.shape==v.shape and np.allclose(w,v,atol=1e-3*max(1,float(np.abs(v).max())),rtol=1e-3) for w in r),f"FAUX sortie {v.shape}"
    print("RES juste",flush=True)
if len(sys.argv)>1: un(sys.argv[1],int(sys.argv[2]),sys.argv[3]=="1");sys.exit()
# PAR=3 : trois cas à la fois (chacun a déjà son processus et son dossier), lignes toujours écrites dans le même ordre
def libre(): return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])//1024
def cas(c):
    n,net,op=c
    import time
    for _ in range(120):   # pas de nouveau cas sous 5 Go libres (deux minutes d'attente au plus)
        if libre()>=5000: break
        time.sleep(1)
    try: p=subprocess.run([sys.executable,__file__,n,op,net],capture_output=True,text=True,timeout=240);o=p.stdout+p.stderr
    except subprocess.TimeoutExpired: o="Error: délai"
    r="juste" if "RES juste" in o else ([l for l in o.splitlines() if "Error" in l or "error" in l.lower()] or ["échec sans message"])[-1][:150]
    return f"{n} opset {op} {'nettoyé' if net=='1' else 'direct'} : {r}"
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(int(os.environ.get("PAR","1"))) as e:
    for l in e.map(cas,[(n,net,op) for n in M for net in ("0","1") for op in ("11","13","17","18","21")]): print(l,flush=True)
