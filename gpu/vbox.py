"""Create, list and delete the codeperf GPU box. Run by the owner; agents never run up or down.

uv run --with verda python gpu/vbox.py keys | avail | list
uv run --with verda python gpu/vbox.py up SSH_KEY_ID [LOCATION]   # spot, FIN-01 by default
uv run --with verda python gpu/vbox.py down [INSTANCE_ID]         # deletes the instance and its OS volume

Only the 96 GB RTX PRO 6000 type is offered (hostname codeperf-rtx): gpt-oss-120b in mxfp4 and
Qwen4-35B-A3B in FP8 both fit in it.
"""
import json
import os
import sys
import time

from verda import VerdaClient
from verda.constants import Actions, InstanceStatus

ITYPE, HOST = "1RTXPRO6000.30V", "codeperf-rtx"
LOC, IMAGE = "FIN-01", "24.04.cuda13.4.docker"
# 11 models need about 191 GB of weights, plus the vLLM image and a margin.
OS_GB = 250
STATE = f"inst-{HOST}.json"

# Verda API credentials live in the owner's hackathon env file, not in this repo.
with open(os.path.expanduser("~/Projects/hackathons/ns27/.env")) as env_file:
    for line in env_file:
        if line.startswith(("VERDA_CLIENT_ID=", "VERDA_CLIENT_SECRET=")):
            k, v = line.strip().split("=", 1)
            os.environ[k] = v.strip("\"'")
v = VerdaClient(os.environ["VERDA_CLIENT_ID"], os.environ["VERDA_CLIENT_SECRET"])
cmd = sys.argv[1]
if cmd == "list":
    for i in v.instances.get():
        print(i.id, i.hostname, i.status, i.instance_type, i.ip, i.is_spot, i.os_volume_id)
elif cmd == "keys":
    for k in v.ssh_keys.get():
        print(k.id, k.name)
elif cmd == "avail":
    for loc in ("FIN-01", "FIN-02", "FIN-03"):
        print(ITYPE, loc, "spot", v.instances.is_available(ITYPE, is_spot=True, location_code=loc))
elif cmd == "up":
    key_id = sys.argv[2]
    loc = sys.argv[3] if len(sys.argv) > 3 else LOC
    inst = v.instances.create(
        instance_type=ITYPE, image=IMAGE, hostname=HOST, description="codeperf S1 session",
        ssh_key_ids=[key_id], location=loc, is_spot=True,
        os_volume={"name": f"{HOST}-os", "size": OS_GB, "on_spot_discontinue": "delete_permanently"},
    )
    print("created", inst.id)
    deadline = time.monotonic() + 900
    while inst.status != InstanceStatus.RUNNING and time.monotonic() < deadline:
        time.sleep(10)
        inst = v.instances.get_by_id(inst.id)
    print(inst.status, inst.ip, inst.os_volume_id)
    with open(STATE, "w") as f:
        json.dump({"id": inst.id, "ip": inst.ip, "vol": inst.os_volume_id}, f)
elif cmd == "down":
    if len(sys.argv) > 2:
        iid = sys.argv[2]
    else:
        with open(STATE) as f:
            iid = json.load(f)["id"]
    inst = v.instances.get_by_id(iid)
    vols = [inst.os_volume_id] if inst.os_volume_id else None
    v.instances.action(inst.id, Actions.DELETE, volume_ids=vols, delete_permanently=bool(vols))
    print("deleted", inst.id, vols)
