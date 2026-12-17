#!/usr/bin/env python3
"""Minimal RunPod GraphQL API helper for launching, inspecting, and terminating GPU pods.

Reads RUNPOD_API_KEY exclusively from the environment. Never logs or writes secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"

# Priority order: best speed/dollar with >=20GB VRAM (for MiniCPM5-1B + Qwen2.5-7B judge)
GPU_PREFERENCE = [
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY"),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE"),
    ("NVIDIA RTX PRO 4000 Blackwell", "SECURE"),
    ("NVIDIA A40", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA RTX A4000", "SECURE"),
]


def gql(query: str, variables: dict | None = None) -> dict:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("ERROR: RUNPOD_API_KEY not set in environment.")
    payload = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "Mozilla/5.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {body[:500]}")


def cmd_status() -> None:
    q = """
    {
      myself {
        clientBalance
        currentSpendPerHr
        pods {
          id
          name
          desiredStatus
          costPerHr
          machine { gpuDisplayName }
          runtime {
            uptimeInSeconds
            ports { ip isIpPublic privatePort publicPort type }
          }
        }
        networkVolumes { id name size }
      }
    }
    """
    res = gql(q)
    print(json.dumps(res["data"]["myself"], indent=2))


def get_pod_ssh(pod_id: str) -> tuple[str | None, int | None, dict]:
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id
        name
        desiredStatus
        costPerHr
        machine { gpuDisplayName }
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    res = gql(q, {"id": pod_id})
    pod = res["data"]["pod"]
    rt = (pod or {}).get("runtime") or {}
    for p in rt.get("ports") or []:
        if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
            return p["ip"], int(p["publicPort"]), pod
    return None, None, pod


def cmd_launch(pubkey_path: str, name: str, disk_gb: int, image: str, gpu_override: str | None, cloud_override: str | None) -> None:
    pubkey = Path(pubkey_path).read_text().strip()
    candidates = [(gpu_override, cloud_override or "ALL")] if gpu_override else GPU_PREFERENCE

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machine { gpuDisplayName }
      }
    }
    """

    pod = None
    last_err = None
    for gpu_id, cloud_type in candidates:
        print(f"Trying {gpu_id} ({cloud_type})...", flush=True)
        inp = {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "gpuTypeId": gpu_id,
            "volumeInGb": 0,
            "containerDiskInGb": disk_gb,
            "minVcpuCount": 4,
            "minMemoryInGb": 16,
            "name": name,
            "imageName": image,
            "ports": "22/tcp",
            "startSsh": True,
            "supportPublicIp": True,
            "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
        }
        try:
            res = gql(mutation, {"input": inp})
            if res.get("errors"):
                last_err = res["errors"][0].get("message", str(res["errors"]))
                print(f"  Unavailable: {last_err}", flush=True)
                continue
            pod = res["data"]["podFindAndDeployOnDemand"]
            if pod and pod.get("id"):
                print(f"Deployed pod {pod['id']} ({pod.get('machine',{}).get('gpuDisplayName')}, ${pod.get('costPerHr')}/hr)!", flush=True)
                break
        except Exception as e:
            last_err = str(e)
            print(f"  Error: {last_err}", flush=True)

    if not pod:
        raise SystemExit(f"Failed to deploy any GPU pod. Last error: {last_err}")

    pod_id = pod["id"]
    print("Waiting for public SSH port to become ready...", flush=True)
    for attempt in range(90):
        ip, port, info = get_pod_ssh(pod_id)
        if ip and port:
            out = {
                "pod_id": pod_id,
                "gpu": (info.get("machine") or {}).get("gpuDisplayName"),
                "cost_per_hr": info.get("costPerHr"),
                "ssh_ip": ip,
                "ssh_port": port,
            }
            print("POD_READY:", json.dumps(out))
            return
        time.sleep(3)
    print(f"WARNING: Timed out waiting for SSH on pod {pod_id}. Check status or terminate.")
    sys.exit(2)


def cmd_terminate(pod_id: str) -> None:
    m = """
    mutation($id: String!) {
      podTerminate(input: { podId: $id })
    }
    """
    res = gql(m, {"id": pod_id})
    print("TERMINATE_RESPONSE:", json.dumps(res))
    time.sleep(2)
    cmd_status()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")

    pl = sub.add_parser("launch")
    pl.add_argument("--pubkey", default="/work/.ssh/runpod_ed25519.pub")
    pl.add_argument("--name", default="minicpm5-persona-sweep")
    pl.add_argument("--disk-gb", type=int, default=40)
    pl.add_argument("--image", default=DEFAULT_IMAGE)
    pl.add_argument("--gpu", default=None)
    pl.add_argument("--cloud", default=None)

    pt = sub.add_parser("terminate")
    pt.add_argument("pod_id")

    args = p.parse_args()
    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "launch":
        cmd_launch(args.pubkey, args.name, args.disk_gb, args.image, args.gpu, args.cloud)
    elif args.cmd == "terminate":
        cmd_terminate(args.pod_id)


if __name__ == "__main__":
    main()
