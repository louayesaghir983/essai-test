#!/bin/bash
# Usage : installe.sh <apt|pip> <arguments d'apt-get ou de pip>
# 3 essais de 5 min au plus : une installation figée est arrêtée puis reprise. Après 3 échecs, code 1 et trace journaux/installation-*.echec, lue par bilan.sh.
q=$1; shift; d=${DELAI_INSTALL:-300}
for i in 1 2 3; do
  a=$SECONDS
  # timeout sous sudo : sans lui, il ne pourrait pas arrêter apt-get
  if [ "$q" = apt ]; then sudo timeout -k 30 "$d" apt-get -o DPkg::Lock::Timeout=60 "$@"; else timeout -k 30 "$d" pip "$@"; fi && exit 0
  r=$?; echo "INSTALLATION : essai $i sur 3 en échec (code $r, $((SECONDS-a)) s) : $q $*" >&2
  [ "$q" = apt ] && sudo timeout -k 30 "$d" dpkg --configure -a >&2
  [ $i = 3 ] || sleep "${PAUSE_INSTALL:-10}"
done
echo "ÉCHEC : INSTALLATION impossible après 3 essais : $q $*" >&2
J=$(dirname "$(readlink -f "$0")")/../journaux; mkdir -p "$J"; echo "$q $*" > "$J/installation-$(date +%s%N)-$$.echec"; exit 1
