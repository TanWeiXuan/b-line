#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# container-check.sh - source it, do not run it:   source scripts/container-check.sh
# xen_gpu_containers prints the names of the running docker / podman containers that can reach the cards, one line,
# space separated (nothing = none). A container counts when it is privileged, has a /dev/dri device (--device), a
# device cgroup rule for the DRM major (226) or for every major, an Intel CDI device (intel.com/...), or bind-mounts
# /dev or /dev/dri. Containers that map no card (a web server, a database) are not counted, nor this project's own
# (label org.xenithium=1: their servers are seen as processes). A running container that cannot be inspected is counted
# by its short id (we cannot tell); one that exited since it was listed is not.
# XEN_OTHER_CONTAINERS_OK=1 skips the check (xen_gpu_containers prints nothing).
xen_gpu_containers() {
  [[ "${XEN_OTHER_CONTAINERS_OK:-0}" == 1 ]] && return 0
  # fields: name | label | privileged | devices | cgroup rules | device requests | bind sources (last: may hold '|')
  local base='{{.Name}}|{{index .Config.Labels "org.xenithium"}}|{{.HostConfig.Privileged}}|{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}'
  # Docker only: podman's inspect has neither field, and a template naming a missing field fails
  local extra='|{{range .HostConfig.DeviceCgroupRules}}{{.}};{{end}}|{{range .HostConfig.DeviceRequests}}{{.Driver}}={{range .DeviceIDs}}{{.}},{{end}};{{end}}'
  local mounts='|{{range .Mounts}}{{.Source}} {{end}}'
  local tool full id ids line name label priv devs rules reqs mnts hit seen=" " out=()
  for tool in docker podman; do
    command -v "$tool" >/dev/null 2>&1 || continue
    full=$base$extra$mounts
    [[ $tool == podman ]] && full=$base'||'$mounts
    ids=$("$tool" ps -q --no-trunc 2>/dev/null || true)
    for id in $ids; do
      [[ "$seen" == *" $id "* ]] && continue  # the same container seen through both (podman-docker)
      seen+="$id "
      if line=$("$tool" container inspect --format "$full" "$id" 2>/dev/null); then :
      elif line=$("$tool" container inspect --format "$base||$mounts" "$id" 2>/dev/null); then :  # docker = podman
      else
        # gone since it was listed: not counted; still running but unreadable: counted
        [[ $'\n'"$("$tool" ps -q --no-trunc 2>/dev/null || true)"$'\n' == *$'\n'"$id"$'\n'* ]] && out+=("${id:0:12}")
        continue
      fi
      IFS='|' read -r name label priv devs rules reqs mnts <<<"$line"
      [[ "$label" == 1 ]] && continue
      hit=0
      [[ "$priv" == true ]] && hit=1
      [[ " $devs" == *" /dev/dri"* ]] && hit=1
      [[ ";$rules" == *";a"* || "$rules" == *" 226:"* || "$rules" == *" *:"* ]] && hit=1
      [[ "$reqs" == *"cdi="*"intel.com/"* ]] && hit=1
      [[ " $mnts" == *" /dev "* || " $mnts" == *" /dev/ "* || " $mnts" == *" /dev/dri "* || " $mnts" == *" /dev/dri/"* ]] && hit=1
      [[ $hit == 1 ]] && out+=("${name#/}")
    done
  done
  printf '%s' "${out[*]:-}"
}
