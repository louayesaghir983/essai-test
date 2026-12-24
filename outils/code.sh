#!/bin/bash
# Télécharge le commit public de dev indiqué dans cible.txt, applique cible.patch, et vérifie qu'on teste exactement le code voulu.
set -e; . ./cible.txt; O=$PWD
git init -q aidge; cd aidge; git fetch -q --depth 1 https://gitlab.eclipse.org/eclipse/aidge/aidge.git "$base"; git checkout -q --detach FETCH_HEAD
[ -s "$O/cible.patch" ] && git apply --index --whitespace=nowarn "$O/cible.patch"
[ "$(git write-tree)" = "$arbre" ] || { echo "code différent de celui attendu"; exit 1; }
echo "code vérifié : base ${base:0:9}, arbre ${arbre:0:9}"
