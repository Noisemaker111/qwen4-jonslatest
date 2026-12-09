#!/usr/bin/env python3
"""Strip per_layer_token_embd.weight from a monolithic Qwen4 GGUF into shard 1 of 2,
verify tensor count/coverage and PLE/MTP raw tensor byte identity, and emit a verified
`<shard1>.package.json` manifest with SHA-256 checksums:
  - `shard1_transfer_ready: true` once shard 1 + spliced donor MTP raw bytes verify on VPS
  - `package_ready: true` ONLY when `--ple-shard` is provided AND its PLE tensor bytes
    match the stripped PLE SHA-256 (`ple_identity_verified: true`).

On the VPS, this removes the 20.27 GiB Q8_0 PLE tensor before transferring to the local PC,
where shard 2 (...-00002-of-00002.gguf) is NTFS-hardlinked to our existing local Q8_0 PLE shard.

Usage:
  python strip_ple_shard.py <input.gguf> <output-00001-of-00002.gguf> [--splice-donor DONOR] [--splice-prefix blk.40.] [--ple-shard SHARD2]
  python strip_ple_shard.py <shard1.gguf> <new-00001-of-00002.gguf> --src-manifest <shard1.gguf.package.json> --splice-donor DONOR
  python strip_ple_shard.py --verify-only <shard1.package.json> [--ple-shard SHARD2] [--splice-donor DONOR]
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter


def add_gguf_py(explicit: str | None) -> None:
    if explicit:
        sys.path.insert(0, explicit)
        return
    for pat in (
        os.environ.get("GGUF_PY", ""),
        "/srv/qwen4/llama.cpp/gguf-py",
        "src/llama.cpp*/gguf-py",
    ):
        if not pat:
            continue
        for hit in glob.glob(pat):
            if os.path.isdir(hit):
                sys.path.insert(0, hit)
                return


def sha256_file(path: str, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_buffer(arr, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    mv = memoryview(arr).cast("B")
    total = len(mv)
    for off in range(0, total, chunk_bytes):
        h.update(mv[off : off + chunk_bytes])
    return h.hexdigest()


def _qtype_name(gguf_mod, ttype) -> str:
    try:
        return gguf_mod.GGMLQuantizationType(ttype).name
    except Exception:
        return str(ttype)


def _tensor_desc(gguf_mod, t) -> dict:
    return {
        "name": t.name,
        "type_id": int(t.tensor_type),
        "type": _qtype_name(gguf_mod, t.tensor_type),
        "shape": [int(x) for x in t.data.shape],
        "nbytes": int(t.data.nbytes),
    }


def _close_reader(reader) -> None:
    if reader is None:
        return
    mm = getattr(getattr(reader, "data", None), "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def verify_package_manifest(
    manifest_path: str,
    *,
    ple_shard: str | None = None,
    splice_donor: str | None = None,
    gguf_py: str | None = None,
) -> dict:
    """Verify an existing `<shard1>.package.json` against shard 1 (and optional local PLE shard 2 / donor)."""
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Package manifest not found: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as mf:
        manifest = json.load(mf)
    if manifest.get("shard1_transfer_ready") is not True and manifest.get("package_ready") is not True:
        raise RuntimeError(
            f"Manifest {manifest_path} is NOT shard1_transfer_ready=true (or package_ready=true)"
        )

    add_gguf_py(gguf_py)
    import gguf

    s1_info = manifest["shard1"]
    s1_path = s1_info["path"]
    if not os.path.isfile(s1_path):
        # Allow relocated sibling shard1 next to manifest
        sibling = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), s1_info["filename"])
        if os.path.isfile(sibling):
            s1_path = sibling
        else:
            raise FileNotFoundError(f"Shard 1 file not found: {s1_path}")

    actual_bytes = os.path.getsize(s1_path)
    if actual_bytes != int(s1_info["bytes"]):
        raise RuntimeError(f"Shard 1 byte length mismatch: got {actual_bytes}, expected {s1_info['bytes']}")
    actual_sha = sha256_file(s1_path)
    if actual_sha != s1_info["sha256"]:
        raise RuntimeError(f"Shard 1 SHA-256 mismatch: got {actual_sha}, expected {s1_info['sha256']}")

    donor_r = None
    donor_by_name = None
    if splice_donor:
        if not os.path.isfile(splice_donor):
            raise FileNotFoundError(f"Splice donor GGUF not found: {splice_donor}")
        donor_r = gguf.GGUFReader(splice_donor)
        donor_by_name = {t.name: t for t in donor_r.tensors}

    r1 = gguf.GGUFReader(s1_path)
    try:
        if len(r1.tensors) != int(s1_info["tensor_count"]):
            raise RuntimeError(
                f"Shard 1 tensor count mismatch: got {len(r1.tensors)}, expected {s1_info['tensor_count']}"
            )
        if r1.fields["split.no"].contents() != 0 or r1.fields["split.count"].contents() != 2:
            raise RuntimeError("Shard 1 split metadata invalid (expected split.no=0, split.count=2)")
        if "split.tensors.count" in r1.fields:
            raise RuntimeError("Shard 1 unexpectedly contains split.tensors.count")
        drop_name = manifest["ple"]["tensor_name"]
        r1_by_name = {t.name: t for t in r1.tensors}
        if drop_name in r1_by_name:
            raise RuntimeError(f"Shard 1 unexpectedly contains dropped PLE tensor {drop_name!r}")

        # Verify spliced/prefix MTP tensors' descriptors AND raw tensor bytes (SHA-256 per tensor)
        prefix_tensors = manifest.get("donor", {}).get("prefix_tensors") or []
        for exp in prefix_tensors:
            name = exp["name"]
            ot = r1_by_name.get(name)
            if ot is None:
                raise RuntimeError(f"Shard 1 missing expected MTP/prefix tensor {name!r}")
            got_desc = (int(ot.tensor_type), [int(x) for x in ot.data.shape], int(ot.data.nbytes))
            exp_desc = (int(exp["type_id"]), list(exp["shape"]), int(exp["nbytes"]))
            if got_desc != exp_desc:
                raise RuntimeError(
                    f"Shard 1 MTP/prefix tensor descriptor mismatch for {name!r}: got {got_desc}, expected {exp_desc}"
                )
            exp_sha = exp.get("tensor_sha256")
            if not exp_sha:
                raise RuntimeError(f"Manifest missing tensor_sha256 for MTP/prefix tensor {name!r}")
            got_sha = sha256_buffer(ot.data)
            if got_sha != exp_sha:
                raise RuntimeError(
                    f"Shard 1 MTP/prefix tensor SHA-256 mismatch for {name!r}: got {got_sha}, expected {exp_sha}"
                )
            if donor_by_name is not None and exp.get("source", "donor") == "donor":
                dt = donor_by_name.get(name)
                if dt is None:
                    raise RuntimeError(f"Donor {splice_donor} missing spliced MTP/prefix tensor {name!r}")
                donor_sha = sha256_buffer(dt.data)
                if got_sha != donor_sha:
                    raise RuntimeError(
                        f"Shard 1 MTP/prefix tensor {name!r} bytes mismatch donor {splice_donor}: "
                        f"got {got_sha}, donor {donor_sha}"
                    )
    finally:
        _close_reader(r1)
        _close_reader(donor_r)
        del r1
        if donor_r is not None:
            del donor_r
        gc.collect()

    ple_verified = False
    if ple_shard:
        if not os.path.isfile(ple_shard):
            raise FileNotFoundError(f"PLE shard 2 not found: {ple_shard}")
        r2 = gguf.GGUFReader(ple_shard)
        try:
            ple_name = manifest["ple"]["tensor_name"]
            matches = [t for t in r2.tensors if t.name == ple_name]
            if len(matches) != 1:
                raise RuntimeError(f"PLE shard 2 expected 1 tensor {ple_name!r}, found {len(matches)}")
            pt = matches[0]
            if (
                int(pt.data.nbytes) != int(manifest["ple"]["nbytes"])
                or int(pt.tensor_type) != int(manifest["ple"]["type_id"])
                or [int(x) for x in pt.data.shape] != list(manifest["ple"]["shape"])
            ):
                raise RuntimeError(
                    f"PLE tensor metadata mismatch in {ple_shard}: got type={pt.tensor_type} shape={list(pt.data.shape)} bytes={pt.data.nbytes}, "
                    f"expected type={manifest['ple']['type_id']} shape={manifest['ple']['shape']} bytes={manifest['ple']['nbytes']}"
                )
            exp_ple_sha = manifest["ple"].get("tensor_sha256")
            if not exp_ple_sha:
                raise RuntimeError(f"Manifest {manifest_path} missing ple.tensor_sha256")
            pt_sha = sha256_buffer(pt.data)
            if pt_sha != exp_ple_sha:
                raise RuntimeError(
                    f"PLE tensor SHA-256 mismatch in {ple_shard}: got {pt_sha}, expected {exp_ple_sha}"
                )
            ple_verified = True
        finally:
            _close_reader(r2)
            del r2
            gc.collect()

    return {
        "ok": True,
        "shard1_transfer_ready": True,
        "ple_identity_verified": ple_verified,
        "ple_shard_verified": ple_verified,
        "package_ready": bool(ple_verified),
        "shard1_path": s1_path,
        "shard1_sha256": actual_sha,
    }


def strip_ple_shard(
    src: str,
    dst: str,
    drop_tensor: str = "per_layer_token_embd.weight",
    splice_donor: str | None = None,
    splice_prefix: str = "blk.40.",
    gguf_py: str | None = None,
    *,
    expected_total_tensors: int | None = None,
    expected_splice_count: int | None = None,
    ple_shard: str | None = None,
    manifest_path: str | None = None,
    src_manifest: str | None = None,
) -> dict:
    if not src or not os.path.isfile(src):
        raise FileNotFoundError(f"Input GGUF not found: {src}")
    if not dst:
        raise ValueError("Output path must be non-empty")
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError(f"Output path must differ from input path: {dst}")
    if splice_donor and not os.path.isfile(splice_donor):
        raise FileNotFoundError(f"Splice donor GGUF not found: {splice_donor}")
    if ple_shard and not os.path.isfile(ple_shard):
        raise FileNotFoundError(f"PLE shard 2 GGUF not found: {ple_shard}")
    if not drop_tensor:
        raise ValueError("--drop-tensor must be non-empty")

    add_gguf_py(gguf_py)
    try:
        import gguf
    except ImportError as exc:
        raise RuntimeError(
            f"Could not import 'gguf' package ({exc}). "
            "Use the project venv Python (e.g. /srv/qwen4/venv/bin/python), pass --gguf-py <path-to-gguf-py>, or set GGUF_PY."
        ) from exc

    if not dst.endswith("-00001-of-00002.gguf"):
        print(f"WARNING: {dst} does not end with -00001-of-00002.gguf", file=sys.stderr)

    dst_abs = os.path.abspath(dst)
    dst_dir = os.path.dirname(dst_abs)
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    manifest_out = manifest_path or f"{dst_abs}.package.json"

    t0 = time.time()
    r = gguf.GGUFReader(src)
    donor = None
    try:
        src_tensor_count = len(r.tensors)
        kept = [t for t in r.tensors if t.name != drop_tensor]
        dropped = [t for t in r.tensors if t.name == drop_tensor]
        if not dropped and src_manifest:
            # Input is an already-stripped shard 1 (e.g. re-splicing blk.40.* MTP after a GPU host had no
            # donor): the PLE tensor's identity comes from that shard's own package manifest.
            with open(src_manifest, encoding="utf-8") as fh:
                src_pkg = json.load(fh)
            if src_pkg.get("shard1", {}).get("sha256") != sha256_file(src):
                raise RuntimeError(f"{src_manifest} does not describe {src} (shard1 sha256 differs)")
            ple_desc = {k: src_pkg["ple"][k] for k in ("type_id", "type", "shape", "nbytes", "tensor_sha256")}
            ple_desc["name"] = drop_tensor
        else:
            if len(dropped) != 1:
                raise RuntimeError(f"Expected 1 tensor named {drop_tensor!r}, found {len(dropped)}")
            dropped_t = dropped[0]
            if int(dropped_t.data.nbytes) <= 0:
                raise RuntimeError(f"Dropped PLE tensor {drop_tensor!r} is empty (0 bytes)")
            ple_desc = _tensor_desc(gguf, dropped_t)
            ple_desc["tensor_sha256"] = sha256_buffer(dropped_t.data)

        existing_names = {t.name for t in kept}
        src_prefix_tensors = [t for t in kept if splice_prefix and t.name.startswith(splice_prefix)]
        spliced = []
        donor_prefix_sha: dict[str, str] = {}
        splice_status = "none"

        if splice_donor:
            donor = gguf.GGUFReader(splice_donor)
            donor_matching = [t for t in donor.tensors if t.name.startswith(splice_prefix)]
            for t in donor_matching:
                donor_prefix_sha[t.name] = sha256_buffer(t.data)
                if t.name not in existing_names:
                    spliced.append(t)
                    existing_names.add(t.name)

            if spliced:
                splice_status = "spliced"
                print(f"Splicing {len(spliced)} tensors ({splice_prefix}*) from {splice_donor}", flush=True)
            elif src_prefix_tensors:
                # Distinguish an already-complete head from genuinely missing tensors (item #19)
                splice_status = "already_present"
                print(
                    f"Head already complete: {len(src_prefix_tensors)} tensors ({splice_prefix}*) already in {src}; 0 spliced from donor",
                    flush=True,
                )
            else:
                raise RuntimeError(
                    f"Genuinely missing {splice_prefix!r} tensors: 0 found in input {src} and 0 matched in donor {splice_donor}"
                )

        all_out = kept + spliced
        spliced_names = {t.name for t in spliced}
        present_prefix_tensors = [t for t in all_out if splice_prefix and t.name.startswith(splice_prefix)]
        if expected_splice_count is not None and len(present_prefix_tensors) != expected_splice_count:
            raise RuntimeError(
                f"MTP/splice tensor count mismatch for prefix {splice_prefix!r}: "
                f"got {len(present_prefix_tensors)}, expected {expected_splice_count}"
            )

        total_tensors = len(all_out) + 1  # +1 for the hardlinked shard-2 PLE tensor
        if expected_total_tensors is not None and total_tensors != expected_total_tensors:
            raise RuntimeError(
                f"Total tensor count mismatch: got {total_tensors} ({len(all_out)} shard1 + 1 PLE), "
                f"expected {expected_total_tensors}"
            )

        if gguf.Keys.General.ARCHITECTURE not in r.fields:
            raise RuntimeError(f"Input GGUF {src} is missing {gguf.Keys.General.ARCHITECTURE!r}")
        arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()

        expected_descs = {t.name: _tensor_desc(gguf, t) for t in all_out}
        prefix_descs = []
        for t in present_prefix_tensors:
            pdesc = _tensor_desc(gguf, t)
            is_from_donor = t.name in spliced_names
            pdesc["source"] = "donor" if is_from_donor else "input"
            pdesc["tensor_sha256"] = donor_prefix_sha[t.name] if is_from_donor else sha256_buffer(t.data)
            if splice_donor and t.name in donor_prefix_sha:
                pdesc["donor_tensor_sha256"] = donor_prefix_sha[t.name]
            prefix_descs.append(pdesc)
        kept_count = len(kept)
        spliced_count = len(spliced)
        dropped_bytes = int(ple_desc["nbytes"])

        tmp_dst = f"{dst}.tmp.{os.getpid()}"
        w = None
        try:
            w = gguf.GGUFWriter(tmp_dst, arch=arch, endianess=r.endianess)
            skip_keys = {
                gguf.Keys.General.ARCHITECTURE,
                "split.no",
                "split.count",
                "split.tensors.count",
            }
            for field in r.fields.values():
                if field.name in skip_keys or field.name.startswith("GGUF."):
                    continue
                vt = field.types[0]
                w.add_key_value(
                    field.name,
                    field.contents(),
                    vt,
                    sub_type=field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None,
                )

            w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT16)
            w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT16)
            # Omit split.tensors.count so PolyStrata's validate_split() accepts our local
            # hardlinked Q8_0 PLE shard 2 regardless of whether shard 1 has 882 or 912 tensors.

            for t in all_out:
                w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_ti_data_to_file()

            written = 0
            for t in all_out:
                w.write_tensor_data(t.data, tensor_endianess=r.endianess)
                written += t.data.nbytes
            w.close()
            w = None
            os.replace(tmp_dst, dst)
        except Exception:
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass
            try:
                if os.path.exists(tmp_dst):
                    os.unlink(tmp_dst)
            except OSError:
                pass
            raise
    finally:
        _close_reader(r)
        _close_reader(donor)
        del r
        if donor is not None:
            del donor
        gc.collect()

    # Post-write read-back verification BEFORE marking shard1_transfer_ready / package_ready (item #19)
    checks = {
        "drop_tensor_removed": False,
        "tensor_count_verified": False,
        "tensor_coverage_verified": False,
        "ple_identity_verified": False,
        "mtp_identity_verified": False,
        "split_metadata_verified": False,
        "sha256_computed": False,
    }
    shard1_errors: list[str] = []
    ple_errors: list[str] = []
    type_counts: Counter = Counter()
    shard2_info = None

    verify_r = gguf.GGUFReader(dst)
    try:
        verify_tensors_by_name = {t.name: t for t in verify_r.tensors}
        out_tensors = {name: _tensor_desc(gguf, t) for name, t in verify_tensors_by_name.items()}
        for d in out_tensors.values():
            type_counts[d["type"]] += 1

        if drop_tensor in out_tensors:
            shard1_errors.append(f"Dropped tensor {drop_tensor!r} still present in shard 1")
        else:
            checks["drop_tensor_removed"] = True

        if len(out_tensors) != len(expected_descs):
            shard1_errors.append(f"Shard 1 tensor count mismatch: got {len(out_tensors)}, expected {len(expected_descs)}")
        else:
            checks["tensor_count_verified"] = True

        missing_names = sorted(set(expected_descs) - set(out_tensors))
        extra_names = sorted(set(out_tensors) - set(expected_descs))
        mismatched = []
        for name, exp in expected_descs.items():
            got = out_tensors.get(name)
            if got is None:
                continue
            if (got["type_id"], got["shape"], got["nbytes"]) != (exp["type_id"], exp["shape"], exp["nbytes"]):
                mismatched.append({"name": name, "expected": exp, "got": got})
        if missing_names or extra_names or mismatched:
            shard1_errors.append(
                f"Tensor coverage mismatch: missing={len(missing_names)} extra={len(extra_names)} mismatched={len(mismatched)}"
            )
        else:
            checks["tensor_coverage_verified"] = True

        # Verify split metadata & architecture
        got_arch = verify_r.fields[gguf.Keys.General.ARCHITECTURE].contents() if gguf.Keys.General.ARCHITECTURE in verify_r.fields else None
        got_no = verify_r.fields["split.no"].contents() if "split.no" in verify_r.fields else None
        got_cnt = verify_r.fields["split.count"].contents() if "split.count" in verify_r.fields else None
        has_tc = "split.tensors.count" in verify_r.fields
        if got_arch != arch or got_no != 0 or got_cnt != 2 or has_tc:
            shard1_errors.append(
                f"Split metadata verification failed: arch={got_arch} split.no={got_no} split.count={got_cnt} has_split_tensors_count={has_tc}"
            )
        else:
            checks["split_metadata_verified"] = True

        # Verify MTP/prefix tensors in output: count, descriptors, AND raw tensor bytes (SHA-256 per tensor)
        if splice_donor or expected_splice_count is not None or prefix_descs:
            out_prefix = [out_tensors[d["name"]] for d in prefix_descs if d["name"] in out_tensors]
            mtp_ok = True
            if len(out_prefix) != len(prefix_descs) or (expected_splice_count is not None and len(out_prefix) != expected_splice_count):
                shard1_errors.append(f"MTP/prefix tensor count verification failed: {len(out_prefix)} vs expected {len(prefix_descs)}")
                mtp_ok = False
            else:
                for exp in prefix_descs:
                    name = exp["name"]
                    ot = verify_tensors_by_name.get(name)
                    if ot is None:
                        shard1_errors.append(f"MTP/prefix tensor {name!r} missing from shard 1 read-back")
                        mtp_ok = False
                        continue
                    got_desc = (int(ot.tensor_type), [int(x) for x in ot.data.shape], int(ot.data.nbytes))
                    exp_desc = (int(exp["type_id"]), list(exp["shape"]), int(exp["nbytes"]))
                    if got_desc != exp_desc:
                        shard1_errors.append(
                            f"MTP/prefix tensor {name!r} descriptor mismatch: got {got_desc}, expected {exp_desc}"
                        )
                        mtp_ok = False
                        continue
                    got_sha = sha256_buffer(ot.data)
                    if got_sha != exp["tensor_sha256"]:
                        shard1_errors.append(
                            f"MTP/prefix tensor {name!r} raw-byte SHA-256 mismatch: got {got_sha}, expected {exp['tensor_sha256']}"
                        )
                        mtp_ok = False
                        continue
                    if exp.get("source") == "donor":
                        donor_sha = donor_prefix_sha.get(name)
                        if not donor_sha or got_sha != donor_sha:
                            shard1_errors.append(
                                f"Spliced MTP tensor {name!r} raw-byte SHA-256 mismatch vs donor: got {got_sha}, donor {donor_sha}"
                            )
                            mtp_ok = False
            checks["mtp_identity_verified"] = mtp_ok
        else:
            checks["mtp_identity_verified"] = True
    finally:
        _close_reader(verify_r)
        del verify_r
        gc.collect()

    # Verify PLE shard 2 identity ONLY when --ple-shard is actually supplied (never true when omitted!)
    if ple_shard:
        r2 = gguf.GGUFReader(ple_shard)
        try:
            ple_matches = [t for t in r2.tensors if t.name == drop_tensor]
            if len(ple_matches) != 1:
                ple_errors.append(f"PLE shard 2 {ple_shard} expected 1 {drop_tensor!r}, found {len(ple_matches)}")
            else:
                pt = ple_matches[0]
                pt_sha = sha256_buffer(pt.data)
                if (int(pt.tensor_type), [int(x) for x in pt.data.shape], int(pt.data.nbytes)) != (
                    ple_desc["type_id"], ple_desc["shape"], ple_desc["nbytes"]
                ):
                    ple_errors.append("PLE shard 2 tensor descriptor mismatch vs stripped PLE tensor")
                elif pt_sha != ple_desc["tensor_sha256"]:
                    ple_errors.append(f"PLE shard 2 tensor SHA-256 mismatch ({pt_sha} != {ple_desc['tensor_sha256']})")
                else:
                    checks["ple_identity_verified"] = True
                shard2_info = {
                    "path": os.path.abspath(ple_shard),
                    "filename": os.path.basename(ple_shard),
                    "bytes": int(os.path.getsize(ple_shard)),
                    "sha256": sha256_file(ple_shard),
                    "verified": checks["ple_identity_verified"],
                }
        finally:
            _close_reader(r2)
            del r2
            gc.collect()
    else:
        checks["ple_identity_verified"] = False

    # Compute SHA-256 checksums for shard 1, parent, and donor
    shard1_sha256 = sha256_file(dst)
    parent_sha256 = sha256_file(src)
    donor_sha256 = sha256_file(splice_donor) if splice_donor else None
    checks["sha256_computed"] = bool(shard1_sha256 and parent_sha256)

    errors = shard1_errors + ple_errors
    shard1_check_keys = (
        "drop_tensor_removed",
        "tensor_count_verified",
        "tensor_coverage_verified",
        "mtp_identity_verified",
        "split_metadata_verified",
        "sha256_computed",
    )
    shard1_transfer_ready = (not shard1_errors) and all(checks[k] for k in shard1_check_keys)
    package_ready = (
        (not errors)
        and shard1_transfer_ready
        and bool(ple_shard)
        and checks["ple_identity_verified"]
    )
    dt = time.time() - t0

    manifest = {
        "schema_version": 2,
        "shard1_transfer_ready": bool(shard1_transfer_ready),
        "package_ready": bool(package_ready),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": arch,
        "shard1": {
            "path": dst_abs,
            "filename": os.path.basename(dst_abs),
            "bytes": int(os.path.getsize(dst_abs)),
            "sha256": shard1_sha256,
            "tensor_count": len(expected_descs),
            "split_no": 0,
            "split_count": 2,
        },
        "parent": {
            "path": os.path.abspath(src),
            "filename": os.path.basename(src),
            "bytes": int(os.path.getsize(src)),
            "sha256": parent_sha256,
            "tensor_count": src_tensor_count,
        },
        "donor": {
            "path": os.path.abspath(splice_donor) if splice_donor else None,
            "filename": os.path.basename(splice_donor) if splice_donor else None,
            "bytes": int(os.path.getsize(splice_donor)) if splice_donor else None,
            "sha256": donor_sha256,
            "splice_prefix": splice_prefix,
            "splice_status": splice_status,
            "spliced_count": spliced_count,
            "present_prefix_count": len(prefix_descs),
            "prefix_tensors": prefix_descs,
        },
        "ple": {
            "tensor_name": drop_tensor,
            "type_id": ple_desc["type_id"],
            "type": ple_desc["type"],
            "shape": ple_desc["shape"],
            "nbytes": ple_desc["nbytes"],
            "tensor_sha256": ple_desc["tensor_sha256"],
            "shard2": shard2_info,
        },
        "coverage": {
            "kept_tensors": kept_count,
            "spliced_tensors": spliced_count,
            "shard1_tensors": len(expected_descs),
            "expected_total_tensors": expected_total_tensors,
            "total_tensors_with_ple": total_tensors,
            "tensor_types_summary": dict(sorted(type_counts.items())),
            "shard1_checks_passed": bool(shard1_transfer_ready),
            "all_checks_passed": bool(package_ready),
        },
        "checks": checks,
        "errors": errors,
        "elapsed_s": round(dt, 3),
    }
    _write_json_atomic(manifest_out, manifest)

    if errors or not shard1_transfer_ready:
        raise RuntimeError(
            f"Package verification failed ({manifest_out} written with "
            f"shard1_transfer_ready={str(shard1_transfer_ready).lower()} package_ready=false): "
            f"{'; '.join(errors)}"
        )

    print(
        f"Stripped {drop_tensor} ({dropped_bytes / 2**30:.2f} GiB), "
        f"spliced {spliced_count} tensors ({splice_status}) -> "
        f"{dst}: {len(expected_descs)}/{total_tensors} tensors, {written / 2**30:.2f} GiB in {dt:.1f} s "
        f"[shard1_transfer_ready={str(shard1_transfer_ready).lower()} package_ready={str(package_ready).lower()} "
        f"sha256={shard1_sha256[:12]} manifest={manifest_out}]",
        flush=True,
    )
    return {
        "kept": kept_count,
        "spliced": spliced_count,
        "total_tensors": total_tensors,
        "dropped_bytes": dropped_bytes,
        "written_bytes": int(written),
        "elapsed_s": round(dt, 3),
        "shard1_transfer_ready": bool(shard1_transfer_ready),
        "ple_identity_verified": bool(checks["ple_identity_verified"]),
        "package_ready": bool(package_ready),
        "splice_status": splice_status,
        "manifest_path": manifest_out,
        "shard1_sha256": shard1_sha256,
        "ple_tensor_sha256": ple_desc["tensor_sha256"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", help="Monolithic input GGUF (or manifest path when --verify-only is set)")
    ap.add_argument("dst", nargs="?", help="Output shard-1 GGUF (must end in -00001-of-00002.gguf)")
    ap.add_argument("--gguf-py", default=None)
    ap.add_argument("--drop-tensor", default="per_layer_token_embd.weight")
    ap.add_argument("--splice-donor", default=None, help="Optional GGUF to copy missing tensors from (e.g. blk.40.* MTP)")
    ap.add_argument("--splice-prefix", default="blk.40.", help="Tensor name prefix to copy from --splice-donor")
    ap.add_argument("--expected-total-tensors", type=int, default=None, help="Fail if shard1 + PLE tensor count differs")
    ap.add_argument("--expected-splice-count", type=int, default=None, help="Fail if present splice-prefix tensor count differs")
    ap.add_argument("--ple-shard", default=None, help="Optional local PLE shard 2 GGUF to verify against stripped PLE tensor")
    ap.add_argument("--manifest", default=None, help="Manifest output path (default: <dst>.package.json)")
    ap.add_argument("--src-manifest", default=None,
                    help="Input is an already-stripped shard 1: take the PLE identity from its .package.json (re-splice MTP)")
    ap.add_argument("--verify-only", action="store_true", help="Verify an existing <shard1>.package.json manifest")
    args = ap.parse_args(argv)
    try:
        if args.verify_only:
            if not args.src:
                raise ValueError("--verify-only requires a manifest path as first positional arg")
            res = verify_package_manifest(
                args.src,
                ple_shard=args.ple_shard,
                splice_donor=args.splice_donor,
                gguf_py=args.gguf_py,
            )
            print(json.dumps(res, indent=2))
            return 0
        if not args.src or not args.dst:
            raise ValueError("Both <src> and <dst> are required unless --verify-only is set")
        strip_ple_shard(
            args.src,
            args.dst,
            drop_tensor=args.drop_tensor,
            splice_donor=args.splice_donor,
            splice_prefix=args.splice_prefix,
            gguf_py=args.gguf_py,
            expected_total_tensors=args.expected_total_tensors,
            expected_splice_count=args.expected_splice_count,
            ple_shard=args.ple_shard,
            manifest_path=args.manifest,
            src_manifest=args.src_manifest,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
