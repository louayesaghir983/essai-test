"""Exporte un modèle ONNX en C++, le compile, et compare TOUTES les valeurs de sortie à onnxruntime
(le main généré n'en affiche que 100). Usage : comparer_export.py <yolo|mnist|fichier.onnx> <dossier> [legacy]
Lancer avec memlimit.sh pour YOLOv11. Code de sortie 0 = juste."""
import os, re, subprocess, sys, time, numpy as np; os.environ["MPLBACKEND"] = "Agg"
import onnx, onnxruntime as ort
import aidge_core as a, aidge_backend_cpu, aidge_onnx, aidge_export_cpp
from aidge_core.export_utils.config import ExportConfig
ici = os.path.dirname(os.path.abspath(__file__)); t0 = time.time(); dit = lambda *v: print(f"[{time.time()-t0:5.0f} s]", *v, flush=True)
f = {"yolo": os.environ["MODELES"]+"/yolov11n_seg.onnx", "mnist": os.environ["MODELES"]+"/mnist_cnn.onnx"}.get(sys.argv[1], sys.argv[1])
f = os.path.abspath(f); sortie = os.path.abspath(sys.argv[2]); os.makedirs(sortie, exist_ok=True); os.chdir(sortie); a.Log.set_console_level(a.Level.Error)
m = onnx.load(f); e = m.graph.input[0]; dims = [d.dim_value for d in e.type.tensor_type.shape.dim]
x = np.random.default_rng(0).random(dims, dtype=np.float32) * (255 if sys.argv[1] == "mnist" else 1)
ref = ort.InferenceSession(f, providers=["CPUExecutionProvider"]).run(None, {e.name: x}); dit("onnxruntime", [r.shape for r in ref])
g = aidge_onnx.convert_onnx_to_aidge(m); a.remove_flatten(g); a.expand_metaops(g, recursive=True); g.set_backend("cpu"); g.set_datatype(a.dtype.float32)
g.forward_dims(dims=[dims], allow_data_dependency=True); t = a.Tensor(x)
if len(dims) == 4: t.set_data_format(a.dformat.nchw, False)
c = ExportConfig(target="host", export_folder="exp", dtype="float32", legacy="legacy" in sys.argv[3:]); c.compile = False
a.export_utils.export(graph=g, config=c, input_tensors=[t]); dit("exporté")
s = open("exp/main.cpp").read(); noms = re.findall(r"^\s*float\s*\*\s*(\w+)\s*=\s*nullptr;", s, re.M)
assert len(noms) == len(ref), f"{len(noms)} sorties dans le main, {len(ref)} attendues"
ecrit = "".join(f'    {{ FILE* fic = fopen("{sortie}/sortie{i}.bin", "wb"); fwrite({n}, sizeof(float), {r.size}, fic); fclose(fic); }}\n' for i, (n, r) in enumerate(zip(noms, ref)))
i = s.rindex("    return 0;"); open("exp/main.cpp", "w").write(s[:i] + ecrit + s[i:])
for cmd in (["cmake", "-S", "exp", "-B", "exp/build"], ["cmake", "--build", "exp/build", "-j", os.environ.get("JOBS", "4")]):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode: print(p.stdout[-1500:], p.stderr[-1500:]); sys.exit("compilation en échec")
dit("compilé"); t1 = time.time(); p = subprocess.run(["./run_export"], cwd="exp/build", capture_output=True, text=True, timeout=300)
dit(f"exécuté en {time.time()-t1:.1f} s, code {p.returncode}"); bon = p.returncode == 0
for i, r in enumerate(ref if bon else []):
    v = np.fromfile(f"sortie{i}.bin", np.float32); np.save(f"attendu{i}.npy", r); E = {}
    for nom, perm in {2: [("NC", (0,1))], 3: [("NCW", (0,1,2)), ("NWC", (0,2,1))], 4: [("NCHW", (0,1,2,3)), ("NHWC", (0,2,3,1))]}.get(r.ndim, [("tel quel", tuple(range(r.ndim)))]):
        q = r.transpose(perm).ravel(); d = np.nan_to_num(np.abs(v - q), nan=np.inf); E[nom] = (float(d.max()), float(d.mean()))
    n, (mx, moy) = min(E.items(), key=lambda k: k[1][1]); amp = float(np.abs(r).max()); ok = mx <= 1e-3 * max(1, amp); bon &= ok
    dit("JUSTE" if ok else "FAUX ", f"sortie {i} {r.shape} lue en {n} : écart max {mx:.2e}, moyen {moy:.2e}, amplitude {amp:.3g}, {v.size} valeurs")
sys.exit(0 if bon else 1)
