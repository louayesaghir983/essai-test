#!/bin/bash
# Usage : severe.sh <dossier aidge> <exemples|hasard|reels> <partie>. Mêmes scripts et mêmes options que le niveau sévère du PC.
# Écrit une ligne par cas dans journaux/severe-*.cas, comparée cas par cas à dev par bilan.sh (outils/severe_dev).
R=$(readlink -f "$1"); s=$2; k=$3; O=$(readlink -f "$(dirname "$0")"); J=$PWD/journaux; mkdir -p "$J" travail; D=$PWD/travail; cd "$D"; f=0; a=$SECONDS
export MPLBACKEND=Agg CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_GENERATOR=Ninja CMAKE_BUILD_PARALLEL_LEVEL=4 MODELES=$D/modeles
prend(){ curl -fsSL --retry 5 --retry-delay 5 -o "$MODELES/$1" "$2" || { echo "TÉLÉCHARGEMENT EN ÉCHEC : $1"; f=1; }; [ -z "$3" ] || echo "$3  $MODELES/$1" | sha256sum -c --quiet || f=1; }
fin(){ echo "$1 rc=$f $((SECONDS-a)) s : $2" | tee "$J/$1.bilan"; exit $f; }
case $s in
 exemples)
  K=("yolov8m" "resnet18" "not yolov8m and not resnet18"); bash "$O/installe.sh" pip install -q --extra-index-url https://download.pytorch.org/whl/cpu torchvision==0.29.2 pandas==3.1.2 pyarrow==27.0.0 || f=1
  if [ "$k" = 2 ]; then # lenet lit MNIST avec aidge_backend_opencv
   bash "$O/installe.sh" apt install -y -qq libopencv-dev > /dev/null || f=1; bash "$O/installe.sh" pip install -q numpy==2.1.3 "scikit-build-core>=0.11" "pybind11>=3.0" pybind11-stubgen || f=1
   export LD_LIBRARY_PATH=$(python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")/aidge_core:$LD_LIBRARY_PATH
   pip install -q --no-deps --no-build-isolation "$R/aidge/aidge_backend_opencv" > "$J/build-opencv.log" 2>&1 || { tail -20 "$J/build-opencv.log"; f=1; }
  fi
  OMP_NUM_THREADS=3 timeout 3000 python -m pytest -v -rfE -p no:cacheprovider "$R/aidge/aidge_export_cpp/aidge_export_cpp/unit_tests/test_examples.py" -k "${K[$k]}" > "$J/exemples-$k.log" 2>&1 || f=1
  grep -aoE '\[[a-z0-9-]+\] (PASSED|FAILED|ERROR)' "$J/exemples-$k.log" | sort -u > "$J/severe-exemples-$k.cas"
  fin "exemples-$k" "$(grep -c PASSED "$J/severe-exemples-$k.cas") passed sur $(wc -l < "$J/severe-exemples-$k.cas")" ;;
 hasard)
  for g in 9000 9100 9200; do OMP_NUM_THREADS=1 timeout 1500 python "$O/severe/export_chaines.py" $g 100 > "$J/chaines-$g.txt" 2> "$J/chaines-$g.err" & done; wait
  for g in 9000 9100 9200; do grep -q '^BILAN' "$J/chaines-$g.txt" || { echo "hasard $g : pas de bilan"; tail -3 "$J/chaines-$g.err"; f=1; }; done
  cat "$J"/chaines-9*.txt | grep -E '^PB' | awk '{print "hasard "$2}' > "$J/severe-hasard.cas"; for g in 9000 9100 9200; do echo "hasard $g $(grep '^BILAN' "$J/chaines-$g.txt")"; done >> "$J/severe-hasard.cas"
  DELAI=120 OMP_NUM_THREADS=2 timeout 2400 python "$O/severe/recettes_simplify.py" > "$J/simplify.txt" 2> "$J/simplify.err"; grep -q '^RES total' "$J/simplify.txt" || { echo "simplify_graph : pas de bilan"; tail -3 "$J/simplify.err"; f=1; }
  grep '^RES' "$J/simplify.txt" | grep -v '^RES total' | awk '{print "simplify "$2" "$3}' > "$J/severe-simplify.cas"
  fin hasard-0 "$(grep -h '^BILAN' "$J"/chaines-9*.txt | grep -oE "'juste': [0-9]+" | grep -oE '[0-9]+' | paste -sd/) justes, simplify_graph $(grep '^RES total' "$J/simplify.txt" | cut -c5-)" ;;
 reels)
  mkdir -p "$MODELES"; H=https://huggingface.co/EclipseAidge; G=https://gitlab.eclipse.org/-/project/5138/uploads
  prend lenet_mnist.onnx $H/LeNet/resolve/main/lenet_mnist.onnx; prend resnet18_imagenet_1k.onnx $H/resnet18/resolve/main/resnet18_imagenet_1k.onnx
  prend mnist_cnn.onnx $G/fc2731c52a5d9777305af7f5edfd5a6a/mnist_cnn.onnx f68b3794f6dfb163a20954cfbb7ec2672d30a4602c6335d80ddc3339da820c45
  prend yolov11n_seg.onnx $G/cebdf79dc5d4dc7bc77e539efb3aacc2/model.onnx fbfc2afada17296be671eb262b82f6b162b5131d01cb3f75689ef92379c8ddb4
  PAR=2 OMP_NUM_THREADS=2 python "$O/severe/reels_onnx.py" > "$J/reels.txt" 2>&1; [ "$(grep -c ' opset .* : ' "$J/reels.txt")" = 40 ] || { echo "reels : 40 cas attendus"; tail -5 "$J/reels.txt"; f=1; }
  grep -a ' opset ' "$J/reels.txt" | cut -c1-90 > "$J/severe-reels.cas"
  for m in "mnist legacy" mnist yolo; do n=${m/ /_}; JOBS=4 timeout 1500 python "$O/severe/comparer_export.py" ${m%% *} "$D/exp_$n" $([ "$m" = "mnist legacy" ] && echo legacy) > "$J/export-$n.txt" 2>&1; echo "export C++ $n : code $? $(grep -aoE 'JUSTE|FAUX|Not applicable on scalars' "$J/export-$n.txt" | sort | uniq -c | tr -s ' ' | paste -sd' ')"; done | tee "$J/severe-export.cas"
  fin reels-0 "$(grep -c ' : juste' "$J/reels.txt") justes sur 40, exports : $(grep -c 'code 0' "$J/severe-export.cas") justes sur 3" ;;
 *) echo "suite inconnue : $s"; exit 2 ;;
esac
