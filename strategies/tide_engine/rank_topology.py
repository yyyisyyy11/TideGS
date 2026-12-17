"""Best-effort startup topology, without initializing CUDA or a communicator."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def _norm_uuid(value):
    text = str(value).strip().lower()
    return text[4:] if text.startswith('gpu-') else text


def _lookup_pci_bus_via_nvidia_smi(gpu_uuid, cuda_visible_devices, cuda_device_index):
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader'],
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3:
            rows.append((parts[0], parts[1], parts[2]))
    if gpu_uuid is not None:
        target = _norm_uuid(gpu_uuid)
        for _, uid, bus in rows:
            if _norm_uuid(uid) == target:
                return bus
    if cuda_visible_devices and cuda_device_index is not None:
        tokens = [t.strip() for t in cuda_visible_devices.split(',') if t.strip()]
        if 0 <= int(cuda_device_index) < len(tokens):
            tok = tokens[int(cuda_device_index)]
            tok_norm = _norm_uuid(tok)
            for idx, uid, bus in rows:
                if idx == tok or _norm_uuid(uid) == tok_norm:
                    return bus
    return None


def write_rank_topology(rank_dir, context, cuda_device_index, torch_module=None):
    row = dict(rank=int(context.rank), world_size=int(context.world_size), pid=os.getpid(),
               hostname=socket.gethostname(), cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
               cuda_device_index=cuda_device_index, gpu_uuid=None, gpu_pci_bus_id=None,
               gpu_numa_node=None, cpu_affinity=None, cpus_allowed_list=None, mems_allowed_list=None)
    try:
        row['cpu_affinity'] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:
        status = Path('/proc/self/status').read_text()
        for line in status.splitlines():
            key, _, value = line.partition(':')
            if key in ('Cpus_allowed_list', 'Mems_allowed_list'):
                row[key.lower()] = value.strip()
    except OSError:
        pass
    try:
        if torch_module is not None and torch_module.cuda.is_available():
            props = torch_module.cuda.get_device_properties(cuda_device_index)
            uuid = getattr(props, 'uuid', None)
            if uuid is not None:
                uid_str = str(uuid)
                row['gpu_uuid'] = uid_str if uid_str.startswith('GPU-') else f'GPU-{uid_str}'
            bus = getattr(props, 'pci_bus_id', None)
            row['gpu_pci_bus_id'] = str(bus) if bus is not None else None
    except Exception:
        pass
    # NVML is optional; UUID lookup respects CUDA_VISIBLE_DEVICES remapping.
    if row['gpu_uuid'] is not None and row['gpu_pci_bus_id'] is None:
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                handle = None
                for candidate in (row['gpu_uuid'], _norm_uuid(row['gpu_uuid'])):
                    try:
                        handle = pynvml.nvmlDeviceGetHandleByUUID(candidate)
                        break
                    except Exception:
                        continue
                if handle is not None:
                    bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
                    row['gpu_pci_bus_id'] = bus.decode() if isinstance(bus, bytes) else str(bus)
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass
    if row['gpu_pci_bus_id'] is None:
        row['gpu_pci_bus_id'] = _lookup_pci_bus_via_nvidia_smi(
            row['gpu_uuid'], row['cuda_visible_devices'], cuda_device_index
        )
    if row['gpu_pci_bus_id']:
        bus = row['gpu_pci_bus_id'].lower()
        # NVML can use an eight-digit PCI domain; sysfs uses four digits.
        parts = bus.split(':')
        if len(parts) == 3:
            bus = ':'.join([parts[0][-4:], *parts[1:]])
        try:
            row['gpu_numa_node'] = int(Path('/sys/bus/pci/devices', bus, 'numa_node').read_text())
        except (OSError, ValueError):
            pass
    row.update(written_unix_ns=time.time_ns(), written_mono_ns=time.monotonic_ns())
    path = Path(rank_dir) / f'rank_topology_rank{context.rank}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2) + '\n')
    return row
