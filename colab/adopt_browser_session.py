"""Adopts a live browser-allocated Colab runtime (bypassing CLI 30s POST 503) into colab-cli sessions.json."""
import argparse
import sys


def select_assignment(assigns, existing_eps, want_acc=None):
    if not assigns:
        raise RuntimeError("No active assignments found on Colab server.")
    cands = [a for a in assigns if getattr(a, "endpoint", None) not in existing_eps]
    pool = cands or assigns
    if want_acc:
        want = want_acc.upper()
        matched = [
            a for a in pool
            if want in str(getattr(getattr(a, "accelerator", None), "name", "")).upper()
        ]
        if not matched:
            avail = ", ".join(
                str(getattr(getattr(a, "accelerator", None), "name", "unknown")) for a in assigns
            )
            raise RuntimeError(f"No Colab assignment matching accelerator {want!r} (available: {avail})")
        return matched[0]
    return pool[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", nargs="?", default="frontier", help="Session name to register in colab-cli")
    ap.add_argument("want_acc", nargs="?", default=None, help="Optional accelerator filter (e.g. L4, H100)")
    args = ap.parse_args(argv)

    from colab_cli.common import State
    from colab_cli.state import SessionState

    try:
        st_ctx = State()
        assigns = st_ctx.client.list_assignments()
    except Exception as exc:
        print(f"Failed to query Colab assignments: {exc}", file=sys.stderr)
        return 1

    existing_eps = set()
    for n in st_ctx.store.list():
        sess = st_ctx.store.get(n)
        if sess and getattr(sess, "endpoint", None):
            existing_eps.add(sess.endpoint)

    try:
        a = select_assignment(assigns, existing_eps, args.want_acc)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    rp = getattr(a, "runtime_proxy_info", None)
    if rp is None or not getattr(rp, "token", None) or not getattr(rp, "url", None):
        print(f"Assignment {getattr(a, 'endpoint', '?')} is missing runtime proxy info.", file=sys.stderr)
        return 1

    s = SessionState(
        name=args.name,
        token=rp.token,
        url=rp.url,
        endpoint=a.endpoint,
        token_expires_at=rp.expires_at(),
        variant=a.variant.name,
        accelerator=a.accelerator.name,
        machine_shape=a.machine_shape.name,
    )
    st_ctx.store.add(s)
    print(f"Adopted {a.endpoint} ({a.accelerator.name}) as session '{args.name}' -> {rp.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
