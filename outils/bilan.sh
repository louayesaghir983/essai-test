#!/bin/bash
# Usage : bilan.sh <journaux> <attendu.txt> : résultats par suite à côté de ceux de dev sur le PC (attendu.txt). Échec si un test non connu échoue ou si une suite n'a rien joué.
C="test_inference_matches\[div-test_div-13\]"; f=0; n(){ cat "$1/$2"-*.log | grep -aE '(passed|failed|skipped|xfailed|error).* in [0-9.]+s' | grep -oE "[0-9]+ $3" | awk '{t+=$1} END{print t+0}'; }
for b in "$1"/*-*.bilan; do [ -e "$b" ] && basename "$b" | sed 's/-[0-9]*\.bilan//'; done | sort -u | while read -r s; do
  [ "$s" = cpp ] && { echo "cpp : $(grep -hoE 'All tests passed.*|test cases:.*' "$1"/cpp-*.bilan | paste -sd';')"; continue; }
  echo "$s : $(n "$1" $s passed) réussis, $(n "$1" $s '(failed|error)') en échec, $(n "$1" $s xfailed) xfail (dev sur le PC : $(awk -v s=$s '$1==s{print $2}' "$2")), $(cat "$1/$s"-*.bilan | grep -oE ' [0-9]+ s :' | awk '{t+=$1} END{print t+0}') s cumulées"; done
for b in "$1"/*.bilan; do [ -e "$b" ] || continue; case $b in */cpp-*) grep -qE 'rc=0(/0)? ' "$b" || { echo "ÉCHEC C++"; f=1; };; *) grep -qE 'rc=0|[1-9][0-9]* (passed|failed)' "$b" || { echo "RIEN JOUÉ : $(cat "$b")"; f=1; };; esac; done
x=$(grep -ahE '^(FAILED|ERROR) ' "$1"/*.log 2>/dev/null | grep -vE "$C" | cut -c1-200 | sort -u); [ -n "$x" ] && { echo "ÉCHECS NON CONNUS :"; echo "$x" | head -40; f=1; }
[ $f = 0 ] && echo "BON : seul échec possible, test_div-13 (connu)"; exit $f
