#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
# make-fake-machine.sh DIR N [RAM_GB]: a fake machine for scripts/install.sh tests: a PCI tree with N Arc Pro B70 cards
# (and one integrated GPU), os-release, meminfo, fake oneAPI, fake docker, hf and compile tools on bin/, and fake b70
# scripts that only log their calls (DIR/calls.log) and start fake-backend.py as the "server". Nothing real runs; no GPU.
# Options (env): CUR_W=N (link width), SWITCHED=1 (cards behind their own switch), PCI_RCS="00,00,40,40" (sysfs
# pci0000:<rc> root-complex bus per card; SHARED_SW=1 puts same-RC cards behind one shared switch), EXTRA_B60=1,
# CLOCKS=1 (drm clock files; drm card numbers in reverse PCI order, as real machines do), RENDER=1 (each card's
# drm/renderD<128+n> in the PCI tree and a plain file DIR/dev/dri/renderD<128+n> standing in for the device node:
# install.sh with BLINE_DEV_DRI=DIR/dev/dri).
set -euo pipefail
D=$(realpath -m "${1:?DIR}"); N=$2; RAM=${3:-256}
HERE=$(cd "$(dirname "$0")" && pwd)
# only ever replace an earlier fake machine (or an empty folder), never anything else
if [ -e "$D" ] && [ -n "$(ls -A "$D" 2>/dev/null)" ] && [ ! -f "$D/os-release" ]; then echo "make-fake-machine: $D exists and is not a fake machine" >&2; exit 1; fi
rm -rf "$D"; mkdir -p "$D"/{sys/bus/pci/devices,sys/bus/pci/drivers/xe,bin,scripts/b70,oneapi/compiler/2026.2.0/bin,oneapi/dnnl/2026.2.0/lib,oneapi/dnnl/2026.2.0/include/oneapi/dnnl,home,data}
dev() {  # addr vendor device class driver cur max
  local p=$D/sys/bus/pci/devices/$1; mkdir -p "$p"
  echo "$2" > "$p/vendor"; echo "$3" > "$p/device"; echo "$4" > "$p/class"
  [ -z "$5" ] || ln -s ../../drivers/"$5" "$p/driver"
  echo "${6:-16}" > "$p/current_link_width"; echo "${7:-16}" > "$p/max_link_width"; echo "16.0 GT/s PCIe" > "$p/current_link_speed"
}
dev 0000:00:02.0 0x8086 0x7d55 0x030000 "" 0 0
for i in $(seq 0 $((N-1))); do dev "0000:$(printf '%02x' $((3+i))):00.0" 0x8086 0xe223 0x030000 xe "${CUR_W:-16}" 16; done
if [ -n "${SWITCHED:-}" ]; then   # cards behind their own PCIe switch: the card reports x1 2.5 GT/s, the root port the slot link
  for i in $(seq 0 $((N-1))); do
    ad="0000:$(printf '%02x' $((3+i))):00.0"; root=$D/sys/devices/pci0000:00/0000:00:$(printf '%02x' $((1+i))).0
    mkdir -p "$root/0000:01:00.0/0000:02:01.0"; mv "$D/sys/bus/pci/devices/$ad" "$root/0000:01:00.0/0000:02:01.0/$ad"
    ln -s "../../../devices/pci0000:00/$(basename "$root")/0000:01:00.0/0000:02:01.0/$ad" "$D/sys/bus/pci/devices/$ad"
    echo 1 > "$root/0000:01:00.0/0000:02:01.0/$ad/current_link_width"; echo 1 > "$root/0000:01:00.0/0000:02:01.0/$ad/max_link_width"; echo "2.5 GT/s PCIe" > "$root/0000:01:00.0/0000:02:01.0/$ad/current_link_speed"
    echo 8 > "$root/current_link_width"; echo 8 > "$root/max_link_width"; echo "16.0 GT/s PCIe" > "$root/current_link_speed"
  done
elif [ -n "${PCI_RCS:-}" ]; then   # sysfs pci0000:<rc> root-complex hierarchy per card (matching real Linux sysfs)
  IFS=, read -ra _rcs <<<"$PCI_RCS"
  for i in $(seq 0 $((N-1))); do
    ad="0000:$(printf '%02x' $((3+i))):00.0"; rc=${_rcs[$i]:-00}
    if [ -n "${SHARED_SW:-}" ]; then
      rp=$D/sys/devices/pci0000:$rc/0000:$rc:01.0
      br="0000:$rc:01.0/0000:a0:00.0/0000:a1:$(printf '%02x' $((1+i))).0"
    else
      rp=$D/sys/devices/pci0000:$rc/0000:$rc:$(printf '%02x' $((1+i))).0
      br="0000:$rc:$(printf '%02x' $((1+i))).0"
    fi
    dst=$D/sys/devices/pci0000:$rc/$br
    mkdir -p "$dst"
    echo "${CUR_W:-16}" > "$rp/current_link_width"; echo 16 > "$rp/max_link_width"; echo "16.0 GT/s PCIe" > "$rp/current_link_speed"
    mv "$D/sys/bus/pci/devices/$ad" "$dst/$ad"
    ln -s "../../../devices/pci0000:$rc/$br/$ad" "$D/sys/bus/pci/devices/$ad"
  done
fi
[ -z "${EXTRA_B60:-}" ] || dev 0000:20:00.0 0x8086 0xe211 0x030000 xe 16 16
if [ -n "${RENDER:-}" ]; then   # render nodes in reverse PCI order (as card numbers often are), files for /dev/dri
  mkdir -p "$D/dev/dri"; r=$((128 + N - 1))
  for i in $(seq 0 $((N-1))); do
    ad="0000:$(printf '%02x' $((3+i))):00.0"; mkdir -p "$D/sys/bus/pci/devices/$ad/drm/renderD$r"; : > "$D/dev/dri/renderD$r"; r=$((r-1))
  done
fi
printf 'ID=ubuntu\nVERSION_ID="26.04"\nPRETTY_NAME="Ubuntu 26.04 LTS"\n' > "$D/os-release"
printf 'MemTotal: %d kB\nMemAvailable: %d kB\n' $((RAM*1048576)) $((RAM*1048576)) > "$D/meminfo"
cat > "$D/oneapi/compiler/2026.2.0/bin/icpx" <<'X'
#!/bin/sh
echo "Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0 (2026.2.0.20261001)"
X
: > "$D/oneapi/dnnl/2026.2.0/lib/libdnnl.so"; : > "$D/oneapi/dnnl/2026.2.0/include/oneapi/dnnl/dnnl.hpp"
printf '#!/bin/sh\nexit 0\n' > "$D/bin/dpkg-deb"
for t in cmake ninja git g++; do printf '#!/bin/sh\nexit 0\n' > "$D/bin/$t"; done
# hermetic lspci: never falls back to the real host's PCI tree (reads FAKE_LSPCI_FILE when set, else empty)
cat > "$D/bin/lspci" <<'X'
#!/bin/sh
if [ -n "${FAKE_LSPCI_FILE:-}" ] && [ -f "$FAKE_LSPCI_FILE" ]; then cat "$FAKE_LSPCI_FILE"; fi
exit 0
X
# sudo: logged; only "tee FILE" into this fake machine is carried out (the clock files), anything else is refused
cat > "$D/bin/sudo" <<X
#!/bin/sh
echo "sudo \$*" >> "\$FAKE_CALLS"
case "\$1:\$2" in "tee:$D/"*) shift; exec tee "\$@" ;; esac
echo "fake sudo: refused" >&2; exit 1
X
if [ -n "${CLOCKS:-}" ]; then   # /sys/class/drm/cardK/device -> the PCI device, with tile0/gt0 and gt1 clock files
  mkdir -p "$D/sys/class/drm"; k=$N
  for i in $(seq 0 $((N-1))); do
    ad="0000:$(printf '%02x' $((3+i))):00.0"; mkdir -p "$D/sys/class/drm/card$k"
    ln -s "../../../bus/pci/devices/$ad" "$D/sys/class/drm/card$k/device"
    for g in gt0 gt1; do mkdir -p "$D/sys/bus/pci/devices/$ad/tile0/$g/freq0"; echo 1200 > "$D/sys/bus/pci/devices/$ad/tile0/$g/freq0/min_freq"; echo 2800 > "$D/sys/bus/pci/devices/$ad/tile0/$g/freq0/rp0_freq"; done
    k=$((k-1))
  done
  mkdir -p "$D/sys/module/pcie_aspm/parameters"; echo "[default] performance powersave powersupersave" > "$D/sys/module/pcie_aspm/parameters/policy"
fi
cat > "$D/bin/docker" <<'X'
#!/bin/sh
exit 0
X
cat > "$D/bin/hf" <<'X'
#!/usr/bin/env bash
# fake: hf download REPO --revision R --local-dir DIR
echo "hf $*" >> "$FAKE_CALLS"
repo=$2; while [ $# -gt 0 ]; do case $1 in --local-dir) dir=$2; shift ;; esac; shift; done
mkdir -p "$dir"
# FAKE_HF_FAIL=FILE: when FILE exists, stop half way once (a part file written, exit 1), as a cut connection does
if [ -n "${FAKE_HF_FAIL:-}" ] && [ -e "$FAKE_HF_FAIL" ]; then rm -f "$FAKE_HF_FAIL"; pf=$dir/part.incomplete
  case $repo in */Qwen4-35B-A3B-B-Line-int4|*/Qwen4-35B-A3B-B-Line-int8) mkdir -p "$dir/.cache/huggingface/download"; pf=$dir/.cache/huggingface/download/trunk-00.safetensors.incomplete ;; esac   # the real hf keeps partial files under .cache
  head -c 4096 /dev/zero > "$pf"; exit 1; fi
case $repo in
  */Qwen4-35B-A3B-B-Line-int4)
    # the pre-baked model: the layout of the real repo (experts-LNN, trunk-NN, ple-int8-NN, config with xenithium_bake, a
    # subfolder, the list, the hub's .gitattributes). FAKE_HF_BAD=FILE: while FILE exists, its first word breaks the
    # download: bad (a changed weight), extra (a file not in the list), link (a symlink), sums (another SHA256SUMS), format.
    mode=; [ -n "${FAKE_HF_BAD:-}" ] && [ -e "$FAKE_HF_BAD" ] && mode=$(cat "$FAKE_HF_BAD")
    fmt=rtn; [ "$mode" = format ] && fmt=other
    # (ple_embedding_dtype inside text_config, where xenithium-bake assemble writes it, as in the real repo's config)
    printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"num_hidden_layers":2,"ple_embedding_dtype":"int8"},"quantization_config":{"quant_method":"auto-round","bits":4,"xenithium_bake":"%s"}}' "$fmt" > "$dir/config.json"
    for f in experts-L00 experts-L01 trunk-00 ple-int8-00; do { echo "$f"; head -c 4096 /dev/zero; } > "$dir/$f.safetensors"; done
    mkdir -p "$dir/runtime/mtp-int4-vhead" "$dir/.cache/huggingface"; echo mtp > "$dir/runtime/mtp-int4-vhead/mtp-dense.safetensors"; echo card > "$dir/README.md"
    echo '* filter=lfs' > "$dir/.gitattributes"; echo meta > "$dir/.cache/huggingface/x"
    [ "$mode" != bad ] || echo changed >> "$dir/trunk-00.safetensors"
    [ "$mode" != extra ] || echo evil > "$dir/evil.safetensors"
    [ "$mode" != link ] || ln -sf /etc/passwd "$dir/link.safetensors"
    m=$(dirname "$0")/../data/qwen4-35b-a3b-bline-int4.sha256
    if [ "$mode" = sums ]; then echo "0000000000000000000000000000000000000000000000000000000000000000  other" > "$dir/SHA256SUMS"
    elif [ -f "$m" ]; then cp "$m" "$dir/SHA256SUMS"; fi ;;
  */Qwen4-35B-A3B-B-Line-int8)
    mode=; [ -n "${FAKE_HF_BAD:-}" ] && [ -e "$FAKE_HF_BAD" ] && mode=$(cat "$FAKE_HF_BAD")
    fmt=rtn8; [ "$mode" = format ] && fmt=other
    printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"num_hidden_layers":2,"ple_embedding_dtype":"int8"},"quantization_config":{"quant_method":"xenithium","bits":8,"xenithium_expert_format":"w8r1","xenithium_bake":"%s"}}' "$fmt" > "$dir/config.json"
    for f in experts-L00 experts-L01 trunk-00 ple-int8-00; do { echo "$f-int8"; head -c 4096 /dev/zero; } > "$dir/$f.safetensors"; done
    mkdir -p "$dir/tokenizer-compat" "$dir/.cache/huggingface"; echo tok > "$dir/tokenizer-compat/tokenizer.json"; echo card8 > "$dir/README.md"   # (no MTP layer in the 8-bit repo)
    echo '* filter=lfs' > "$dir/.gitattributes"; echo meta > "$dir/.cache/huggingface/x"
    [ "$mode" != bad ] || echo changed >> "$dir/trunk-00.safetensors"
    [ "$mode" != extra ] || echo evil > "$dir/evil.safetensors"
    [ "$mode" != link ] || ln -sf /etc/passwd "$dir/link.safetensors"
    m=$(dirname "$0")/../data/qwen4-35b-a3b-bline-int8.sha256
    if [ "$mode" = sums ]; then echo "0000000000000000000000000000000000000000000000000000000000000000  other" > "$dir/SHA256SUMS"
    elif [ -f "$m" ]; then cp "$m" "$dir/SHA256SUMS"; fi ;;
  */Qwen4-35B-A3B)
    printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"num_hidden_layers":2}}' > "$dir/config.json"
    echo '{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}' > "$dir/model.safetensors.index.json"
    for i in 1 2; do head -c 4096 /dev/zero | tr '\0' "$i" > "$dir/model-0000$i-of-00002.safetensors"; done ;;
  */Qwen3.8-Flash-Next-W4A16-AutoRound)
    mode=; [ -n "${FAKE_HF_BAD:-}" ] && [ -e "$FAKE_HF_BAD" ] && mode=$(cat "$FAKE_HF_BAD")
    printf '{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp","text_config":{"num_hidden_layers":2,"hidden_size":2560},"quantization_config":{"quant_method":"auto-round","bits":4,"group_size":128,"sym":true}}' > "$dir/config.json"
    echo '{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}' > "$dir/model.safetensors.index.json"
    for i in 1 2; do head -c 4096 /dev/zero | tr '\0' "$i" > "$dir/model-0000$i-of-00002.safetensors"; done
    mkdir -p "$dir/.cache/huggingface"; echo meta > "$dir/.cache/huggingface/x"
    [ "$mode" != bad ] || echo changed >> "$dir/model-00001-of-00002.safetensors" ;;
  *Qwen3.8-Flash-Next-DFlash2)
    mode=; [ -n "${FAKE_HF_BAD:-}" ] && [ -e "$FAKE_HF_BAD" ] && mode=$(cat "$FAKE_HF_BAD")
    printf '{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2560}' > "$dir/config.json"
    head -c 20000000 /dev/zero > "$dir/model.safetensors"
    [ "$mode" != bad ] || echo changed >> "$dir/model.safetensors" ;;
  *Dflash2)
    printf '{"architectures":["DFlash2DraftModel"],"model_type":"qwen3"}' > "$dir/config.json"
    head -c 20000000 /dev/zero > "$dir/model.safetensors" ;;
esac
X
S=$D/scripts/b70
cat > "$S/get-neo-26.44.sh" <<'X'
#!/usr/bin/env bash
echo "get-neo NEO_DIR=$NEO_DIR" >> "$FAKE_CALLS"
mkdir -p "$NEO_DIR/root/usr/lib/x86_64-linux-gnu" "$NEO_DIR/root/usr/bin"
: > "$NEO_DIR/root/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"; printf '#!/bin/sh\n' > "$NEO_DIR/root/usr/bin/ocloc-26.44.1"; chmod +x "$NEO_DIR/root/usr/bin/ocloc-26.44.1"
X
cat > "$S/build-ze-loader.sh" <<'X'
#!/usr/bin/env bash
echo "build-ze-loader $ZE_LOADER_DIR" >> "$FAKE_CALLS"
mkdir -p "$ZE_LOADER_DIR/lib"; : > "$ZE_LOADER_DIR/lib/libze_loader.so.1"
X
cat > "$S/build.sh" <<'X'
#!/usr/bin/env bash
echo "build $* ZE=${ZE_LOADER_DIR:-unset}" >> "$FAKE_CALLS"
if [ -n "${FAKE_FAIL_BUILD:-}" ] && [ -e "$FAKE_FAIL_BUILD" ]; then rm -f "$FAKE_FAIL_BUILD"; echo "fake compile error" >&2; exit 1; fi
mkdir -p "$BUILD"; : > "$BUILD/xenithium-server"; chmod +x "$BUILD/xenithium-server"; echo "100% tests passed, 0 tests failed out of 12"
X
cat > "$S/bake.sh" <<'X'
#!/usr/bin/env bash
# the layout xenithium-bake assemble writes: no index file; experts-LNN, trunk-NN, ple-int8-* and a config with
# quantization_config (auto-round for 4-bit, xenithium w8r1 for BITS=8, xenithium_bake)
echo "bake ${BITS:+BITS=$BITS }SRC=$SRC OUT=$OUT BUILD=${BUILD:-unset}" >> "$FAKE_CALLS"
mkdir -p "$OUT" "$OUT.work/ple"
if [ "${BITS:-4}" = 8 ]; then
  printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"num_hidden_layers":2,"ple_embedding_dtype":"int8"},"quantization_config":{"quant_method":"xenithium","bits":8,"xenithium_expert_format":"w8r1","xenithium_bake":"rtn8"}}' > "$OUT/config.json"
else
  printf '{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"num_hidden_layers":2},"quantization_config":{"quant_method":"auto-round","bits":4,"xenithium_bake":"rtn"}}' > "$OUT/config.json"
fi
for f in experts-L00 experts-L01 trunk-00 ple-int8-00; do head -c 4096 /dev/zero > "$OUT/$f.safetensors"; done
X
for c in 1 2; do
  n=$([ $c = 1 ] && echo CARD || echo CARDS)
  cat > "$S/serve-${c}card.sh" <<X
#!/usr/bin/env bash
# as the real serve scripts: an 8-bit bake (w8r1) is served as qwen4-35b-a3b-w8, on one card too (serve-1card.sh sets XEN_W8_ONE_CARD=1 itself)
served=qwen4-35b-a3b; w8tag=
if grep -Eq '"xenithium_expert_format": *"w8r1"' "\$MODEL/config.json" 2>/dev/null; then
  served=qwen4-35b-a3b-w8; [ ${c} = 1 ] && { export XEN_W8_ONE_CARD=1; w8tag="W8ONE=\$XEN_W8_ONE_CARD "; }; fi
echo "serve-${c}card $n=\$$n PORT=\$PORT HOST=\$HOST MODEL=\$MODEL DRAFTER=\$DRAFTER OK=\${XEN_OTHER_SERVER_OK:-} HOT=\${XEN_HOT_RANK:-} SERVE_ENV=\${SERVE_ENV:-} NEO_DIR=\${NEO_DIR:-} \${w8tag}args=\$*" >> "\$FAKE_CALLS"
[ ! -e "\${FAKE_CRASH:-/nonexistent}" ] || { echo "fake crash at start" >&2; exit 3; }
while [ \$# -gt 0 ]; do case \$1 in --api-key-file) K=\$2; shift ;; --kv-spill-dir) mkdir -p "\$2" ;; esac; shift; done
exec python3 -I "$HERE/fake-backend.py" --port "\$PORT" --host "\$HOST" --name "${c}c-\$$n-\$PORT" --key-file "\$K" --served "\$served"
X
done
cat > "$S/serve-qwen38.sh" <<X
#!/usr/bin/env bash
served=\${SERVED_NAME:-qwen38-flash-next-w4a16-intel}
echo "serve-qwen38 CARDS=\${CARDS:-} P2P=\${XEN_P2P_MODE:-} SLOTS=\${XEN_SLOTS:-} PLE=\${XEN_PLE_RESIDENT:-} PORT=\$PORT HOST=\$HOST MODEL=\$MODEL DRAFTER=\${DRAFTER:-} OK=\${XEN_OTHER_SERVER_OK:-} HOT=\${XEN_HOT_RANK:-} SERVE_ENV=\${SERVE_ENV:-} NEO_DIR=\${NEO_DIR:-} args=\$*" >> "\$FAKE_CALLS"
[ ! -e "\${FAKE_CRASH:-/nonexistent}" ] || { echo "fake crash at start" >&2; exit 3; }
while [ \$# -gt 0 ]; do case \$1 in --api-key-file) K=\$2; shift ;; --kv-spill-dir) mkdir -p "\$2" ;; esac; shift; done
exec python3 -I "$HERE/fake-backend.py" --port "\$PORT" --host "\$HOST" --name "q38-\${CARDS:-0}-\$PORT" --key-file "\$K" --served "\$served"
X
chmod +x "$D"/bin/*
# the checksum list of the fake pre-baked models + Qwen3.8 checkpoint/drafter
T=$(mktemp -d); ( PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download x/Qwen4-35B-A3B-B-Line-int4 --local-dir "$T/m" && cd "$T/m" &&
  find . -type f -not -path './.cache/*' -not -name .gitattributes -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > "$D/data/qwen4-35b-a3b-bline-int4.sha256" )
( PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download x/Qwen4-35B-A3B-B-Line-int8 --local-dir "$T/m8" && cd "$T/m8" &&
  find . -type f -not -path './.cache/*' -not -name .gitattributes -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > "$D/data/qwen4-35b-a3b-bline-int8.sha256" )
( PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir "$T/q38" && cd "$T/q38" &&
  sha256sum model-0000*.safetensors > "$D/data/qwen38-w4a16-intel.sha256" )
( PATH="$D/bin:$PATH" FAKE_CALLS=/dev/null "$D/bin/hf" download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir "$T/q38d" && cd "$T/q38d" &&
  sha256sum model.safetensors > "$D/data/qwen38-flash-next-dflash2.sha256" ); rm -rf "$T"
chmod +x "$S"/*.sh "$D"/bin/* "$D"/oneapi/compiler/2026.2.0/bin/icpx
echo "$D"
