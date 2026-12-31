#!/bin/bash
# Usage : partie.sh <dossier aidge> <suite> <nombre de parts> <processus> <numéros de parts...>
# Mêmes options que sur le PC. Un journal par part dans journaux/.
R=$(readlink -f "$1"); s=$2; n=$3; np=$4; shift 4
O=$(readlink -f "$(dirname "$0")"); J=$PWD/journaux; mkdir -p "$J" "$R/.cbuild/tests/run"; ln -sfn "$R/examples" "$R/.cbuild/examples"
une(){ i=$1; a=$SECONDS
  case $s in
    core)   m=core; A=(.) ;;
    cpu)    m=backend_cpu; A=(.) ;;
    onnx)   m=onnx; A=(. --ignore=test_model_zoo.py) ;;
    quant)  m=quantization; A=(.) ;;
    ops)    m=export_cpp; A=(test_operators.py -k 'not Broadcasted_n_dims.5 and not large_inputs and not N.128') ;;
    lourd)  m=export_cpp; A=(test_operators.py -k N.128) ;;
    geants) m=export_cpp; A=(test_operators.py -k 'Broadcasted_n_dims.5 or large_inputs') ;;
    zoo)    m=onnx; M=(ConvNeXt 3dUNet); A=(test_model_zoo.py -k "test_forward and ${M[$i]}") ;; # un modèle par part
    zooreste) m=onnx; A=(test_model_zoo.py -k 'not (test_forward and (ConvNeXt or 3dUNet))') ;;
    exp)    m=export_cpp; A=(test_export.py) ;;
    # tous les autres fichiers, y compris ceux ajoutés par le correctif testé
    autres) m=export_cpp; A=($(cd "$R/aidge/aidge_export_cpp/aidge_export_cpp/unit_tests" && ls test_*.py | grep -vxE 'test_(operators|export|examples|sbc_benchmark)\.py')) ;;
    *) echo "suite inconnue : $s"; return 2 ;;
  esac
  d=$R/.cbuild/tests/run/$s-$i; rm -rf "$d"; mkdir -p "$d/tmp"; cp -r "$R/aidge/aidge_$m/aidge_$m/unit_tests" "$d/$m"; [ $m = export_cpp ] && ln -sfn "$R/aidge/aidge_export_cpp/aidge_export_cpp/"{kernels,static,templates} "$d/"; cd "$d/$m" || return 2
  # Modèles pris avec plusieurs essais : GitHub refuse parfois un téléchargement (503) et le test échoue pour rien
  [ $s = onnx ] && python - <<'P' | while read -r f u; do curl -fsSL --remove-on-error --retry 6 --retry-all-errors --retry-max-time 240 -o "$f" "$u"; done
import re
t=open("test_onnx_inputs_outputs.py").read()
for f,u in re.findall(r'"(\w+)": \{\s*"url": "([^"]+)"',t): print(f+".onnx",u)
P
  [ $s = zoo ] && export SHARD=0/1 || export SHARD=$i/$n
  export TMPDIR=$d/tmp OMP_NUM_THREADS=1 PYTHONPATH=$O/plug
  export CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_C_COMPILER_LAUNCHER=ccache CCACHE_BASEDIR=$R CCACHE_NOHASHDIR=1
  F=(); G=(); [ $m = export_cpp ] && { export PYTHONHASHSEED=0; F=(setarch -R); G=(-p graine); }
  # Un test bloqué écrit où il en est après 10 min, puis la part est arrêtée : le journal est gardé
  case $s in geants) L=30m ;; *) L=20m ;; esac
  timeout -k 30 $L "${F[@]}" ${PYTHON:-python} -m pytest -q -o faulthandler_timeout=600 -p shard "${G[@]}" -p no:cacheprovider $([ $s = zoo ] && echo "-rxX --xfail-tb") ${EXTRA:-} "${A[@]}" > "$J/$s-$i.log" 2>&1; r=$?
  echo "$s-$i rc=$r $((SECONDS-a)) s : $(grep -aoE '[0-9]+ (passed|failed)[^=]*' "$J/$s-$i.log" | tail -1)" | tee "$J/$s-$i.bilan"
  [ $r = 0 ] && rm -rf "$d"; return $r; }
export -f une; export R s n O J
printf '%s\n' "$@" | xargs -P "$np" -I{} bash -c 'une {}'
