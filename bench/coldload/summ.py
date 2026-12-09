import sys,json
for l in sys.stdin:
    try: r=json.loads(l)
    except Exception: print(l.rstrip()[:300]); continue
    lp=r.get('load_profile_ms',{})
    print(r['name'], 'ready',r.get('ready_s'), 'load',lp.get('total'), 'dense',lp.get('dense_upload'),'alloc',lp.get('alloc'),'fill',lp.get('fill_expert_cache'),'settle',lp.get('settle_fill'), 'pf_ms',r.get('prefill_ms'),'first_tok',r.get('first_generated_token_s'),'tps',r.get('decode_tps'),'sha',r.get('token_ids_sha12'),'vram',r['peak_vram_mib'],'ram',r['peak_private_ram_mib'],'err',r.get('error'), r['log'][-20:])
