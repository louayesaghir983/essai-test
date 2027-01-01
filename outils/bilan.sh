#!/bin/bash
# Usage : bilan.sh <journaux> <attendu.txt> : résultats par suite à côté de ceux de dev sur le PC (attendu.txt). Échec si un test non connu échoue ou si une suite n'a rien joué.
C="test_inference_matches\[div-test_div-13\]"; f=0; n(){ cat "$1/$2"-*.log | grep -aE '(passed|failed|skipped|xfailed|error).* in [0-9.]+s' | grep -oE "[0-9]+ $3" | awk '{t+=$1} END{print t+0}'; }
for b in "$1"/*-*.bilan; do [ -e "$b" ] && basename "$b" | sed 's/-[0-9]*\.bilan//'; done | sort -u | while read -r s; do
  case $s in exemples|hasard|reels) grep -h . "$1/$s"-*.bilan; continue ;; esac
  [ "$s" = cpp ] && { echo "cpp : $(grep -hoE 'All tests passed.*|test cases:.*' "$1"/cpp-*.bilan | paste -sd';')"; continue; }
  echo "$s : $(n "$1" $s passed) réussis, $(n "$1" $s '(failed|error)') en échec, $(n "$1" $s xfailed) xfail (dev sur le PC : $(awk -v s=$s '$1==s{print $2}' "$2")), $(cat "$1/$s"-*.bilan | grep -oE ' [0-9]+ s :' | awk '{t+=$1} END{print t+0}') s cumulées"; done
for b in "$1"/*.bilan; do [ -e "$b" ] || continue; case $b in */cpp-*) grep -qE 'rc=0(/0)? ' "$b" || { echo "ÉCHEC C++"; f=1; };; *) grep -qE 'rc=0|[1-9][0-9]* (passed|failed)' "$b" || { echo "RIEN JOUÉ : $(cat "$b")"; f=1; };; esac; done
# sévère : comparé cas par cas à dev joué sur les mêmes machines
V=$(dirname "$2")/severe_dev; for c in "$1"/severe-*.cas; do [ -e "$c" ] || continue; r=$V/$(basename "$c"); [ -s "$r" ] || { echo "$(basename "$c" .cas) : pas encore de référence de dev"; continue; }
  # cas qui varient d'un passage à l'autre sur dev lui-même (PC et GitHub) : mis à part
  tri(){ awk 'NR==FNR{v[$0]=1;next} !($1" "$2 in v)' "$V/variables.txt" "$1" | sort; }; e=$(diff <(tri "$r") <(tri "$c") | grep '^[<>]'); [ -z "$e" ] && echo "$(basename "$c" .cas) : comme dev, cas par cas" || { echo "$(basename "$c" .cas) : DIFFÉRENT de dev, à lire (< dev, > cette version)"; df=1; echo "$e" | head -30; }; done
for b in "$1"/{exemples,hasard,reels}-*.bilan; do [ -e "$b" ] && ! grep -q 'rc=0 ' "$b" && { echo "SÉVÈRE EN ÉCHEC : $(cat "$b")"; f=1; }; done
x=$(grep -ahE '^(SUB)?(FAILED|ERROR)[ (]' "$1"/*.log 2>/dev/null | grep -vE "$C" | cut -c1-200 | sort -u); [ -n "$x" ] && { echo "ÉCHECS NON CONNUS :"; echo "$x" | head -40; f=1; }
# une installation impossible : la série n'est jamais validée, même si les tests joués passent
i=$(cat "$1"/installation-*.echec 2>/dev/null | cut -c1-200 | sort -u); [ -n "$i" ] && { echo "INSTALLATION EN ÉCHEC, à rejouer (série non validée, les échecs ci-dessus peuvent venir de là) :"; echo "$i"; f=1; }
[ $f = 0 ] && echo "BON${df:+, MAIS SÉVÈRE DIFFÉRENT DE DEV (à lire)} : seul échec possible, test_div-13 (connu)"; exit $f
