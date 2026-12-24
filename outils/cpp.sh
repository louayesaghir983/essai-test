#!/bin/bash
# Compile un module avec ses tests C++, puis les joue. Usage : cpp.sh <dossier aidge> <0 = core, 1 = cpu>
# Pour cpu, le core est celui déjà compilé par la machine « compile » (même code), installé avant.
R=$(readlink -f "$1"); J=$PWD/journaux; mkdir -p "$J" "$PWD/t"; B=$PWD/build; a=$SECONDS; k=$2
case $k in 0) n=core; m=core;; 1) n=cpu; m=backend_cpu;; *) echo "partie inconnue : $k"; exit 1;; esac
export CMAKE_CXX_COMPILER_LAUNCHER=ccache CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_GENERATOR=Ninja CMAKE_BUILD_PARALLEL_LEVEL=4
pip install -q numpy==2.1.3 "scikit-build-core>=0.11" "pybind11>=3.0" pybind11-stubgen
SP=$(python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
[ $n = cpu ] && C=$SP/aidge_core || C=$B/core
export LD_LIBRARY_PATH=$B/$n/_deps/catch2-build/src:$B/$n:$C:$LD_LIBRARY_PATH
pip install -q --no-deps --force-reinstall --no-build-isolation "$R/aidge/aidge_$m" -C build-dir="$B/$n" -C cmake.define.AIDGE_BUILD_TESTING=ON > "$J/build-$n.log" 2>&1 || { tail -30 "$J/build-$n.log"; echo "cpp $n compilation rc=1 0 s" > "$J/cpp-$k.bilan"; exit 1; }
echo "compilé en $((SECONDS-a)) s"; ccache -s | grep -iE 'hits|misses' | head -4; a=$SECONDS
(cd t; timeout 1200 "$B/$n/unit_tests/aidge_${m}_tests" > "$J/cpp-$n.log" 2>&1); r=$?
tail -n 3 "$J/cpp-$n.log" | tee "$J/cpp-$k.bilan"; echo "cpp $n rc=$r $((SECONDS-a)) s" | tee -a "$J/cpp-$k.bilan"; [ $r = 0 ]
